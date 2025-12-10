from typing import Callable, Union, Iterable, Tuple
import warnings
import numpy as np
import torch
import torch.nn as nn
import jax.numpy as jnp
from functools import partial, reduce
from operator import mul
import torch.nn.functional as F
import pickle


def _canonicalize_tuple(x):
    if isinstance(x, Iterable):
        return tuple(x)
    else:
        return (x,)


def _normalize_axes(axes, ndim):
    return tuple(ax if ax >= 0 else ndim + ax for ax in axes)


def _convert_to_activation_function(fn_or_string: Union[str, Callable]) -> Callable:
    """Convert a string to an activation function."""
    if fn_or_string == "linear":
        return lambda x: x
    elif fn_or_string == "gelu":
        return partial(F.gelu, approximate="tanh")
    elif isinstance(fn_or_string, str):
        return getattr(F, fn_or_string)
    elif callable(fn_or_string):
        return fn_or_string
    else:
        raise ValueError(
            f"don't know how to convert {fn_or_string} to an activation function"
        )


class MlpBlock(nn.Module):
    """Transformer MLP block that applies one or more activations and merges outputs.

    This block projects the input to an intermediate dimension, applies the specified
    activations, and projects back to the original dimension.
    """

    def __init__(
        self,
        input_dim,
        intermediate_dim=2048,
        activations=("relu", "gelu"),
        kernel_init=None,
        intermediate_dropout_rate=0.1,
        dtype=torch.float32,
    ):
        super(MlpBlock, self).__init__()
        self.intermediate_dim = intermediate_dim
        self.activations = activations
        self.kernel_init = (
            kernel_init if kernel_init is not None else nn.init.kaiming_uniform_
        )
        self.intermediate_dropout_rate = intermediate_dropout_rate
        self.dtype = dtype

        # Define the dense layers
        self.dense_layers = nn.ModuleDict()
        for idx, _ in enumerate(self.activations):
            dense_name = "wi" if len(self.activations) == 1 else f"wi_{idx}"
            self.dense_layers[dense_name] = DenseGeneral(
                input_dim,
                self.intermediate_dim,
                dtype=self.dtype,
                kernel_init=self.kernel_init,
            )

        self.dropout = nn.Dropout(self.intermediate_dropout_rate)
        self.wo = DenseGeneral(
            self.intermediate_dim,
            features=input_dim,
            dtype=self.dtype,
            kernel_init=self.kernel_init,  # Update the name here
        )

    def forward(self, inputs, decode=False):
        """Applies intermediate dense layers, activations, and a final projection.

        Args:
            inputs: Tensor of shape [batch, length, emb_dim].
            decode: Boolean indicating inference mode (affects dropout usage).

        Returns:
            Output tensor of the same shape as inputs.
        """
        # Iterate over specified MLP input activation functions.
        activations = []
        for idx, act_fn in enumerate(self.activations):
            dense_name = "wi" if len(self.activations) == 1 else f"wi_{idx}"
            x = self.dense_layers[dense_name](inputs)
            x = _convert_to_activation_function(act_fn)(x)
            activations.append(x)

        # Take elementwise product of above intermediate activations.
        x = reduce(mul, activations)

        # Apply dropout and final dense output projection.
        x = self.dropout(x) if not decode else x

        output = self.wo(x)
        return output

    def convert_params_to_jax(self):
        params = self.state_dict()
        jax_params = {}
        # {"dense_layers.wi_i.kernel" : torch tensor} -> {"wi.kernel" : jax tensor}
        jax_params["wo"] = self.wo.convert_params_to_jax()
        for key, _ in params.items():
            if "dense_layers" in key:
                dense_layer_key = key.split(".")[1]
                jax_params[dense_layer_key] = self.dense_layers[
                    dense_layer_key
                ].convert_params_to_jax()
        return jax_params


class DenseGeneral(nn.Module):
    """A linear transformation (without bias) with flexible axes.

    Attributes:
      features: tuple with numbers of output features.
      axis: tuple with axes to apply the transformation on.
      dtype: the dtype of the computation (default: float32).
      kernel_init: initializer function for the weight matrix.
    """

    def __init__(
        self,
        input_dim,
        features: Union[Iterable[int], int],
        axis: Union[Iterable[int], int] = -1,
        dtype=torch.float32,
        kernel_init=None,
        kernel_axes: Tuple[str, ...] = (),
    ):
        super(DenseGeneral, self).__init__()
        self.features = _canonicalize_tuple(features)
        self.axis = _canonicalize_tuple(axis)
        self.input_dim = _canonicalize_tuple(input_dim)
        self.dtype = dtype
        self.kernel_init = (
            kernel_init if kernel_init is not None else nn.init.kaiming_uniform_
        )
        self.kernel_axes = kernel_axes
        kernel_shape = self.input_dim + self.features
        self.kernel = nn.Parameter(torch.empty(kernel_shape, dtype=self.dtype))
        self.kernel_init(self.kernel)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Applies a linear transformation to the inputs along multiple dimensions.

        Args:
          inputs: The nd-array to be transformed.

        Returns:
          The transformed input.
        """
        inputs = inputs.to(self.dtype)
        axis = _normalize_axes(self.axis, inputs.ndimension())

        # Perform the dot product
        contract_ind = tuple(range(0, len(axis)))
        output = torch.tensordot(inputs, self.kernel, dims=(axis, contract_ind))

        return output

    def convert_params_to_jax(self):
        # concatenate input and output dimensions of kernel
        kernel = self.kernel.detach().numpy()
        kernel = kernel.reshape((np.prod(self.input_dim), np.prod(self.features)))
        jax_params = {"kernel": jnp.array(kernel)}
        return jax_params


class LayerNorm(nn.Module):
    """T5 Layer normalization operating on the last axis of the input data."""

    def __init__(self, emb_dim, epsilon=1e-6, dtype=torch.float32):
        super(LayerNorm, self).__init__()
        self.epsilon = epsilon
        self.dtype = dtype
        self.scale = nn.Parameter(torch.ones(emb_dim, dtype=dtype))

    def forward(self, x):
        x = x.to(torch.float32)
        mean2 = torch.mean(x * x, dim=-1, keepdim=True)
        y = x * torch.rsqrt(mean2 + self.epsilon)
        return y * self.scale

    def convert_params_to_jax(self):
        return {"scale": self.scale.detach().numpy()}


class MultiHeadDotProductAttention(nn.Module):
    """Multi-head dot-product attention."""

    def __init__(
        self,
        num_heads,
        head_dim,
        input_dim,
        dtype=torch.float32,
        dropout_rate=0.0,
        kernel_init=None,
        float32_logits=False,
    ):
        super(MultiHeadDotProductAttention, self).__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.dropout_rate = dropout_rate
        self.kernel_init = (
            kernel_init if kernel_init is not None else nn.init.kaiming_uniform_
        )
        self.float32_logits = float32_logits

        # Define the projection layers for query, key, and value
        self.query_proj = DenseGeneral(
            input_dim,
            (self.num_heads, self.head_dim),
            dtype=self.dtype,
            kernel_init=self.kernel_init,
        )
        self.key_proj = DenseGeneral(
            input_dim,
            (self.num_heads, self.head_dim),
            dtype=self.dtype,
            kernel_init=self.kernel_init,
        )
        self.value_proj = DenseGeneral(
            input_dim,
            (self.num_heads, self.head_dim),
            dtype=self.dtype,
            kernel_init=self.kernel_init,
        )

        # Define the output projection layer
        self.out_proj = DenseGeneral(
            (self.num_heads, self.head_dim),
            input_dim,
            axis=(-2, -1),
            dtype=self.dtype,
            kernel_init=self.kernel_init,
        )

    def forward(
        self,
        inputs_q,
        inputs_kv,
        mask=None,  # shape [seq_len, seq_len]
        bias=None,
        decode=False,
    ):
        # Project inputs_q to multi-headed q/k/v
        query = self.query_proj(inputs_q)  # [bacth, seq_len, num_heads, head_dim]
        key = self.key_proj(inputs_kv)  # [bacth, seq_len, num_heads, head_dim]
        value = self.value_proj(inputs_kv)  # [bacth, seq_len, num_heads, head_dim]

        # Reshape query, key, value to [batch, num_heads, length, head_dim]
        query = query.view(query.size(0), query.size(1), self.num_heads, self.head_dim)
        key = key.view(key.size(0), key.size(1), self.num_heads, self.head_dim)
        value = value.view(value.size(0), value.size(1), self.num_heads, self.head_dim)

        # Convert the boolean attention mask to an attention bias
        if mask is not None:
            # attention mask in the form of attention bias
            attention_bias = torch.where(mask, -1e10, 0)
        else:
            attention_bias = None

        # Apply provided bias and converted mask bias
        if bias is not None:
            if attention_bias is not None:
                attention_bias = attention_bias + bias
            else:
                attention_bias = bias
        elif attention_bias is not None:
            bias = attention_bias

        # Compute attention weights
        attn_weights = torch.einsum(
            "bqhd,bkhd->bhqk", query, key
        )  # [batch, num_heads, seq_len, seq_len]

        # Apply attention bias
        if bias is not None:
            attn_weights += bias

        # Normalize the attention weights
        attn_weights = F.softmax(attn_weights, dim=-1)

        # Apply dropout to attention weights
        attn_weights = (
            F.dropout(attn_weights, p=self.dropout_rate, training=self.training)
            if not decode
            else attn_weights
        )

        # Compute the attention output
        attn_output = torch.einsum("bhqk,bkhd->bqhd", attn_weights, value)

        # Project the attention output to the original input dimension
        output = self.out_proj(attn_output)
        return output

    def convert_params_to_jax(self):
        jax_params = {
            "query": self.query_proj.convert_params_to_jax(),
            "key": self.key_proj.convert_params_to_jax(),
            "value": self.value_proj.convert_params_to_jax(),
            "out": self.out_proj.convert_params_to_jax(),
        }
        return jax_params


class Embed(nn.Module):
    """A parameterized function from integers [0, n) to d-dimensional vectors.

    Attributes:
        num_embeddings: number of embeddings.
        features: number of feature dimensions for each embedding.
        dtype: the dtype of the embedding vectors.
        embedding_init: embedding initializer.
        one_hot: whether to use one-hot encoding.
    """

    def __init__(
        self,
        num_embeddings,
        features,
        cast_input_dtype=None,
        dtype=torch.float32,
        attend_dtype=None,
        embedding_init=None,
        one_hot=False,
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.features = features
        self.cast_input_dtype = cast_input_dtype
        self.dtype = dtype
        self.attend_dtype = attend_dtype
        self.embedding_init = embedding_init
        self.one_hot = one_hot
        self.embedding = nn.Parameter(
            torch.empty(num_embeddings, features, dtype=self.dtype)
        )
        if self.embedding_init is not None:
            self.embedding_init(self.embedding)
        else:
            nn.init.normal_(self.embedding)

    def forward(self, inputs):
        """Embeds the inputs along the last dimension."""
        if self.cast_input_dtype:
            inputs = inputs.type(self.cast_input_dtype)
        assert inputs.dtype in [
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        ], "Input type must be an integer or unsigned integer."
        if self.one_hot:
            one_hot = nn.functional.one_hot(
                inputs, num_classes=self.num_embeddings
            ).type(self.dtype)
            output = torch.matmul(one_hot, self.embedding)
        else:
            output = nn.functional.embedding(inputs, self.embedding)
        return output

    def attend(self, query):
        """Attend over the embedding using a query array."""
        dtype = self.attend_dtype if self.attend_dtype is not None else self.dtype
        embedding_t = self.embedding.transpose(0, 1).type(dtype)
        return torch.matmul(query, embedding_t)

    def convert_params_to_jax(self):
        return {"embedding": self.embedding.detach().numpy()}


class FixedEmbed(nn.Module):
    """Fixed (not learnable) embeddings specified by the initializer function.

    Attributes:
      features: dimension of each position embedding
      max_length: The maximum supported length.
      embedding_init: Initializer function for embeddings (default: sinusoidal)
      dtype: The DType to use for the embeddings.
    """

    def __init__(self, features, max_length=2048, dtype=torch.float32):
        super(FixedEmbed, self).__init__()
        self.features = features
        self.max_length = max_length
        self.dtype = dtype

        shape = (self.max_length, self.features)
        pe = np.zeros(shape, dtype=np.float32)
        position = np.arange(0, max_length)[:, np.newaxis]
        scale_factor = -np.log(10000.0) / (features // 2 - 1)
        div_term = np.exp(np.arange(0, features // 2) * scale_factor)
        pe[:, : features // 2] = np.sin(position * div_term)
        pe[:, features // 2 : 2 * (features // 2)] = np.cos(position * div_term)
        embedding = torch.from_numpy(pe).to(dtype)

        # Register as non-trainable buffer
        self.register_buffer("embedding", embedding, persistent=False)

    def forward(self, inputs):
        """Returns the fixed position embeddings for the given inputs.

        Args:
          inputs: <int>[batch_size, seq_len] input position indices.

        Returns:
          <float>[batch_size, seq_len, features] position embeddings.
        """
        return self.embedding[inputs]

    def convert_params_to_jax(self):
        return {}
