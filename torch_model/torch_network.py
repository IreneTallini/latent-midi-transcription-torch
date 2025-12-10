from typing import Any, Sequence
from immutabledict import immutabledict
import torch
import torch.nn as nn
from torch_model.torch_layers import (
    DenseGeneral,
    Embed,
    FixedEmbed,
    LayerNorm,
    MultiHeadDotProductAttention,
    MlpBlock,
)
from torch import nn
from dataclasses import dataclass
from typing import Any, Sequence
import pickle
from torch_model.codebook_patterns import (
    ParallelPatternProvider,
    DelayedPatternProvider,
    UnrolledPatternProvider,
    CoarseFirstPattern,
    MusicLMPattern,
)

PATTERNS = immutabledict(
    {
        "parallel": ParallelPatternProvider,
        "delay": DelayedPatternProvider,
        "unroll": UnrolledPatternProvider,
        "coarse_first": CoarseFirstPattern,
        "musiclm": MusicLMPattern,
    }
)


@dataclass
class T5Config:
    """Global hyperparameters used to configure the T5 model.

    This includes vocabulary size, hidden dimensions, and other parameters that
    influence the structure and behavior of the transformer encoder-decoder.
    """

    vocab_size: int
    # Activation dtypes.
    dtype: Any = torch.float32
    emb_dim: int = 512
    num_heads: int = 8
    num_encoder_layers: int = 6
    num_decoder_layers: int = 6
    head_dim: int = 64
    mlp_dim: int = 2048
    mlp_activations: Sequence[str] = ("relu",)
    dropout_rate: float = 0.1


class EncoderLayer(nn.Module):
    """Transformer encoder layer that processes input embeddings."""

    def __init__(self, config):
        super().__init__()
        cfg = config

        # Attention block.
        self.pre_attention_layer_norm = LayerNorm(emb_dim=cfg.emb_dim, dtype=cfg.dtype)
        self.self_attention = MultiHeadDotProductAttention(
            num_heads=cfg.num_heads,
            head_dim=cfg.head_dim,
            input_dim=cfg.emb_dim,
            dropout_rate=cfg.dropout_rate,
            dtype=cfg.dtype,
        )
        self.dropout1 = nn.Dropout(p=cfg.dropout_rate)

        # MLP block.
        self.pre_mlp_layer_norm = LayerNorm(emb_dim=cfg.emb_dim, dtype=cfg.dtype)
        self.mlp = MlpBlock(
            input_dim=cfg.emb_dim,
            intermediate_dim=cfg.mlp_dim,
            activations=cfg.mlp_activations,
            intermediate_dropout_rate=cfg.dropout_rate,
            dtype=cfg.dtype,
        )
        self.dropout2 = nn.Dropout(p=cfg.dropout_rate)

    def forward(self, inputs, encoder_mask=None, decode=False):
        """Runs the encoder layer's attention and MLP blocks.

        Args:
            inputs: Tensor of shape [batch, length, emb_dim].
            encoder_mask: Optional mask tensor to omit certain positions.
            decode: Boolean indicating whether we're in inference mode.

        Returns:
            Tensor of shape [batch, length, emb_dim] after processing.
        """

        # Attention block.
        assert (
            inputs.dim() == 3
        ), f"Input shape should be [batch, len, emb_dim], got {inputs.shape}"
        x = self.pre_attention_layer_norm(inputs)
        x = self.self_attention(x, x, encoder_mask, decode=decode)
        x = self.dropout1(x)
        x = x + inputs

        # MLP block.
        y = self.pre_mlp_layer_norm(x)
        y = self.mlp(y, decode=decode)
        y = self.dropout2(y)
        y = y + x

        return y

    def convert_params_to_jax(self):
        return {
            "pre_attention_layer_norm": self.pre_attention_layer_norm.convert_params_to_jax(),
            "attention": self.self_attention.convert_params_to_jax(),
            "mlp": self.mlp.convert_params_to_jax(),
            "pre_mlp_layer_norm": self.pre_mlp_layer_norm.convert_params_to_jax(),
        }


class DecoderLayer(nn.Module):
    """Transformer decoder layer that attends to the encoder output."""

    def __init__(self, config):
        super().__init__()
        cfg = config

        # Self attention block
        self.pre_self_attention_layer_norm = LayerNorm(
            emb_dim=cfg.emb_dim, dtype=cfg.dtype
        )
        self.self_attention = MultiHeadDotProductAttention(
            num_heads=cfg.num_heads,
            head_dim=cfg.head_dim,
            input_dim=cfg.emb_dim,
            dtype=cfg.dtype,
            dropout_rate=cfg.dropout_rate,
        )
        self.dropout1 = nn.Dropout(p=cfg.dropout_rate)

        # Cross attention block
        self.pre_cross_attention_layer_norm = LayerNorm(
            emb_dim=cfg.emb_dim, dtype=cfg.dtype
        )
        self.encoder_decoder_attention = MultiHeadDotProductAttention(
            num_heads=cfg.num_heads,
            head_dim=cfg.head_dim,
            input_dim=cfg.emb_dim,
            dtype=cfg.dtype,
            dropout_rate=cfg.dropout_rate,
        )
        self.dropout2 = nn.Dropout(p=cfg.dropout_rate)

        # MLP block
        self.pre_mlp_layer_norm = LayerNorm(emb_dim=cfg.emb_dim, dtype=cfg.dtype)
        self.mlp = MlpBlock(
            input_dim=cfg.emb_dim,
            intermediate_dim=cfg.mlp_dim,
            activations=cfg.mlp_activations,
            intermediate_dropout_rate=cfg.dropout_rate,
            dtype=cfg.dtype,
        )
        self.dropout3 = nn.Dropout(p=cfg.dropout_rate)

    def forward(
        self,
        inputs,
        encoded,
        decoder_mask=None,
        encoder_decoder_mask=None,
        decode=False,
    ):
        """Runs the decoder's self-attention, cross-attention, and MLP blocks.

        Args:
            inputs: Tensor of shape [batch, length, emb_dim] for the decoder input.
            encoded: The encoder output to attend to.
            decoder_mask: Mask for decoder self-attention.
            encoder_decoder_mask: Mask for encoder-decoder cross-attention.
            decode: Boolean indicating inference mode.

        Returns:
            Decoder output tensor of shape [batch, length, emb_dim].
        """
        x = self.pre_self_attention_layer_norm(inputs)
        x = self.self_attention(x, x, decoder_mask, decode=decode)
        x = self.dropout1(x) if not decode else x
        x = x + inputs

        # Cross attention block
        y = self.pre_cross_attention_layer_norm(x)
        y = self.encoder_decoder_attention(
            y, encoded, encoder_decoder_mask, decode=decode
        )
        y = self.dropout2(y) if not decode else y
        y = y + x

        # MLP block
        z = self.pre_mlp_layer_norm(y)
        z = self.mlp(z, decode=decode)
        z = self.dropout3(z) if not decode else z
        z = z + y

        return z

    def convert_params_to_jax(self):
        return {
            "pre_self_attention_layer_norm": self.pre_self_attention_layer_norm.convert_params_to_jax(),
            "self_attention": self.self_attention.convert_params_to_jax(),
            "pre_cross_attention_layer_norm": self.pre_cross_attention_layer_norm.convert_params_to_jax(),
            "encoder_decoder_attention": self.encoder_decoder_attention.convert_params_to_jax(),
            "pre_mlp_layer_norm": self.pre_mlp_layer_norm.convert_params_to_jax(),
            "mlp": self.mlp.convert_params_to_jax(),
        }


class Encoder(nn.Module):
    """A stack of encoder layers for the Transformer."""

    # main_input_name = "encoder_input_embeds"

    def __init__(self, config):
        super().__init__()
        cfg = config
        self.dtype = cfg.dtype  # Store dtype as class attribute
        self.use_tokens = cfg.use_tokens
        self.codebook_interleaving_pattern = cfg.codebook_interleaving_pattern
        assert (
            self.codebook_interleaving_pattern in PATTERNS.keys()
        ), f"Pattern {self.codebook_interleaving_pattern} not found in {PATTERNS.keys()}"
        self.codebook_blank_token = cfg.codebook_blank_token

        if cfg.use_tokens:
            # Token embedder
            self.token_embedder = Embed(
                num_embeddings=cfg.vocab_size
                + 1,  # add a token for the special codebook token
                features=cfg.emb_dim,
                dtype=cfg.dtype,
                attend_dtype=torch.float32,  # for logit training stability
                embedding_init=lambda x: nn.init.normal_(x, std=1.0),
                one_hot=True,
            )
        else:
            self.input_projection = DenseGeneral(
                input_dim=cfg.emb_dim,
                features=cfg.emb_dim,
                dtype=cfg.dtype,
                kernel_init=nn.init.xavier_normal_,
            )

        # Position embedder
        self.position_embedder = FixedEmbed(features=cfg.emb_dim, dtype=cfg.dtype)

        # Dropout
        self.dropout = nn.Dropout(p=cfg.dropout_rate)

        # Stack of encoder layers
        self.layers = nn.ModuleList(
            [EncoderLayer(config=cfg) for _ in range(cfg.num_encoder_layers)]
        )

        # Final layer norm
        self.encoder_norm = LayerNorm(emb_dim=cfg.emb_dim, dtype=cfg.dtype)

    def forward(
        self,
        encoder_inputs_embeds=None,
        encoder_input_ids=None,
        encoder_mask=None,
        decode=False,
        **kwargs,
    ):
        """Applies the stack of encoder layers.

        Args:
            inputs_embeds: Input embeddings to encode.
            encoder_mask: Mask tensor for the encoder.
            decode: Boolean indicating inference mode.

        Returns:
            Encoded representations after the final encoder layer.
        """
        # assert that if use_tokens is True, encoder_input_ids is not None
        assert (
            self.use_tokens and encoder_input_ids is not None
        ) or not self.use_tokens, (
            "If use_tokens is True, encoder_input_ids must be provided"
        )
        # if it is false, encoder_inputs_embeds must be provided
        assert (
            not self.use_tokens and encoder_inputs_embeds is not None
        ) or self.use_tokens, (
            "If use_tokens is False, encoder_inputs_embeds must be provided"
        )

        if self.use_tokens:
            # shape is [batch, codebook_size, length]
            pattern_instance = PATTERNS[self.codebook_interleaving_pattern](
                encoder_input_ids.shape[-2]
            )
            pattern = pattern_instance.get_pattern(
                timesteps=encoder_input_ids.shape[-1]
            )
            sequence_codes, _, _ = pattern.build_pattern_sequence(
                encoder_input_ids, self.codebook_blank_token
            )
            encoder_inputs_embeds = self.token_embedder(
                sequence_codes
            )  # [batch, codebook_size, length, depth]
            encoder_inputs_embeds = encoder_inputs_embeds.sum(dim=1)

        else:
            encoder_inputs_embeds = self.input_projection(encoder_inputs_embeds)

        assert encoder_inputs_embeds.dim() == 3  # [batch, length, depth]

        # Get sequence length and create position indices
        seq_length = encoder_inputs_embeds.shape[-2]
        inputs_positions = torch.arange(
            seq_length, device=encoder_inputs_embeds.device
        )[None, :]

        # Add position embeddings
        x = encoder_inputs_embeds + self.position_embedder(inputs_positions)
        x = self.dropout(x) if not decode else x

        # Apply encoder layers
        for layer in self.layers:
            x = layer(x, encoder_mask, decode=decode)

        # Apply final layer norm and dropout
        x = self.encoder_norm(x)
        x = self.dropout(x) if not decode else x

        return x

    def convert_params_to_jax(self):
        params = {
            "continuous_inputs_projection": self.input_projection.convert_params_to_jax(),
            "encoder_norm": self.encoder_norm.convert_params_to_jax(),
        }

        for i, layer in enumerate(self.layers):
            params[f"layers_{i}"] = layer.convert_params_to_jax()

        return params


class Decoder(nn.Module):
    """A stack of decoder layers that forms the decoder part of the transformer."""

    def __init__(self, config):
        super().__init__()
        cfg = config
        self.config = cfg  # Store config for logits_via_embedding check
        self.dtype = cfg.dtype  # Store dtype as class attribute

        # Token embedder
        self.token_embedder = Embed(
            num_embeddings=cfg.vocab_size,
            features=cfg.emb_dim,
            dtype=cfg.dtype,
            attend_dtype=torch.float32,  # for logit training stability
            embedding_init=lambda x: nn.init.normal_(x, std=1.0),
            one_hot=True,
        )

        # Position embedder
        self.position_embedder = FixedEmbed(features=cfg.emb_dim, dtype=cfg.dtype)

        # Dropout
        self.dropout = nn.Dropout(p=cfg.dropout_rate)

        # Stack of decoder layers
        self.layers = nn.ModuleList(
            [DecoderLayer(config=cfg) for _ in range(cfg.num_decoder_layers)]
        )

        # Final layer norm
        self.decoder_norm = LayerNorm(emb_dim=cfg.emb_dim, dtype=cfg.dtype)

        # Output projection if not using shared embeddings
        self.logits_dense = DenseGeneral(
            input_dim=cfg.emb_dim,
            features=cfg.vocab_size,
            dtype=torch.float32,  # Use float32 for stability
            kernel_init=nn.init.xavier_normal_,
        )

    def forward(
        self,
        encoder_hidden_states,
        decoder_input_tokens,
        decoder_positions=None,
        decoder_mask=None,
        encoder_decoder_mask=None,
        decode=False,
        **kwargs,
    ):
        """Applies the stack of decoder layers.

        Args:
            encoder_hidden_states: Output from the encoder.
            decoder_input_tokens: Token IDs for the decoder.
            decode: Boolean indicating inference mode.

        Returns:
            The logits or hidden states produced by the decoder.
        """
        cfg = self.config
        assert decoder_input_tokens.dim() == 2  # [batch, len]

        # Get sequence length and create position indices if not provided
        seq_length = decoder_input_tokens.shape[-1]
        if decoder_positions is None:
            decoder_positions = torch.arange(
                seq_length, device=decoder_input_tokens.device
            )[None, :]

        # Embed tokens and positions
        y = self.token_embedder(decoder_input_tokens.to(torch.int64))
        y = y + self.position_embedder(decoder_positions)
        y = self.dropout(y) if not decode else y

        # Apply decoder layers
        for i, layer in enumerate(self.layers):
            y = layer(
                y,
                encoder_hidden_states,
                decoder_mask=decoder_mask,
                encoder_decoder_mask=encoder_decoder_mask,
                decode=decode,
            )

        # Apply final layer norm and dropout
        y = self.decoder_norm(y)
        y = self.dropout(y) if not decode else y

        # Generate logits
        if cfg.logits_via_embedding:
            # Use the transpose of embedding matrix for logit transform
            logits = self.token_embedder.attend(y)
            # Correctly normalize pre-softmax logits for this shared case
            logits = logits / (y.shape[-1] ** 0.5)
        else:
            logits = self.logits_dense(y)

        return logits.to(self.dtype)

    def convert_params_to_jax(self):
        params = {
            "token_embedder": self.token_embedder.convert_params_to_jax(),
            "decoder_norm": self.decoder_norm.convert_params_to_jax(),
        }

        # Add decoder layers
        for i, layer in enumerate(self.layers):
            params[f"layers_{i}"] = layer.convert_params_to_jax()

        # Add logits dense if not using shared embeddings
        if not self.config.logits_via_embedding:
            params["logits_dense"] = self.logits_dense.convert_params_to_jax()

        return params
