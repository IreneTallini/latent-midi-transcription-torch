import numpy as np
import torch
from t5x import checkpoints

from torch_model.torch_models import TransformerConfig

config = TransformerConfig(
    vocab_size=1536,
    dtype=torch.float32,
    emb_dim=512,
    num_heads=6,
    num_encoder_layers=8,
    num_decoder_layers=8,
    head_dim=64,
    mlp_dim=1024,
    mlp_activations=("gelu", "linear"),
    dropout_rate=0.0,
    bos_token_id=0,
    eos_token_id=1,
    is_encoder_decoder=True,
    pad_token_id=0,
    use_tokens=False,
)
def convert_params_to_torch(jax_model, config):
    """
    Converts JAX model parameters to PyTorch format.

    Args:
        jax_model (dict): JAX model parameters from checkpoint
        config (T5Config): Model configuration with architecture details

    Returns:
        dict: PyTorch state dict
    """
    torch_dict = {}
    params = jax_model["params"]

    def unflatten_kernel(kernel, input_shape, output_shape):
        """Unflatten a JAX kernel from 2D back to its original shape."""
        kernel = np.array(kernel)
        if len(input_shape) > 1 or len(output_shape) > 1:
            kernel = kernel.reshape(input_shape + output_shape)
        return torch.tensor(kernel)

    # Convert encoder parameters
    for layer_idx in range(config.num_encoder_layers):
        layer_key = f"layers_{layer_idx}"
        if layer_key not in params["encoder"]:
            break

        layer = params["encoder"][layer_key]
        attention_shape = (config.num_heads, config.head_dim)
        input_dim = (config.emb_dim,)

        # Attention weights need to be unflattened
        torch_dict[f"encoder.layers.{layer_idx}.self_attention.query_proj.kernel"] = (
            unflatten_kernel(
                layer["attention"]["query"]["kernel"], input_dim, attention_shape
            )
        )
        torch_dict[f"encoder.layers.{layer_idx}.self_attention.key_proj.kernel"] = (
            unflatten_kernel(
                layer["attention"]["key"]["kernel"], input_dim, attention_shape
            )
        )
        torch_dict[f"encoder.layers.{layer_idx}.self_attention.value_proj.kernel"] = (
            unflatten_kernel(
                layer["attention"]["value"]["kernel"], input_dim, attention_shape
            )
        )
        torch_dict[f"encoder.layers.{layer_idx}.self_attention.out_proj.kernel"] = (
            unflatten_kernel(
                layer["attention"]["out"]["kernel"], attention_shape, input_dim
            )
        )

        # Layer norms
        torch_dict[f"encoder.layers.{layer_idx}.pre_attention_layer_norm.scale"] = (
            torch.tensor(layer["pre_attention_layer_norm"]["scale"])
        )
        torch_dict[f"encoder.layers.{layer_idx}.pre_mlp_layer_norm.scale"] = (
            torch.tensor(layer["pre_mlp_layer_norm"]["scale"])
        )

        # MLP layers
        mlp_shape = (config.mlp_dim,)
        if "wi_0" in layer["mlp"]:
            torch_dict[f"encoder.layers.{layer_idx}.mlp.dense_layers.wi_0.kernel"] = (
                unflatten_kernel(layer["mlp"]["wi_0"]["kernel"], input_dim, mlp_shape)
            )
            torch_dict[f"encoder.layers.{layer_idx}.mlp.dense_layers.wi_1.kernel"] = (
                unflatten_kernel(layer["mlp"]["wi_1"]["kernel"], input_dim, mlp_shape)
            )
        else:
            torch_dict[f"encoder.layers.{layer_idx}.mlp.dense_layers.wi.kernel"] = (
                unflatten_kernel(layer["mlp"]["wi"]["kernel"], input_dim, mlp_shape)
            )
        torch_dict[f"encoder.layers.{layer_idx}.mlp.wo.kernel"] = unflatten_kernel(
            layer["mlp"]["wo"]["kernel"], mlp_shape, input_dim
        )

    # Encoder specific layers
    torch_dict["encoder.input_projection.kernel"] = unflatten_kernel(
        params["encoder"]["continuous_inputs_projection"]["kernel"],
        (config.emb_dim,),
        (config.emb_dim,),
    )
    torch_dict["encoder.encoder_norm.scale"] = torch.tensor(
        params["encoder"]["encoder_norm"]["scale"]
    )

    # Convert decoder parameters
    for layer_idx in range(config.num_decoder_layers):
        layer_key = f"layers_{layer_idx}"
        if layer_key not in params["decoder"]:
            break

        layer = params["decoder"][layer_key]
        attention_shape = (config.num_heads, config.head_dim)
        input_dim = (config.emb_dim,)

        # Self attention weights
        torch_dict[f"decoder.layers.{layer_idx}.self_attention.query_proj.kernel"] = (
            unflatten_kernel(
                layer["self_attention"]["query"]["kernel"], input_dim, attention_shape
            )
        )
        torch_dict[f"decoder.layers.{layer_idx}.self_attention.key_proj.kernel"] = (
            unflatten_kernel(
                layer["self_attention"]["key"]["kernel"], input_dim, attention_shape
            )
        )
        torch_dict[f"decoder.layers.{layer_idx}.self_attention.value_proj.kernel"] = (
            unflatten_kernel(
                layer["self_attention"]["value"]["kernel"], input_dim, attention_shape
            )
        )
        torch_dict[f"decoder.layers.{layer_idx}.self_attention.out_proj.kernel"] = (
            unflatten_kernel(
                layer["self_attention"]["out"]["kernel"], attention_shape, input_dim
            )
        )

        # Cross attention
        torch_dict[
            f"decoder.layers.{layer_idx}.encoder_decoder_attention.query_proj.kernel"
        ] = unflatten_kernel(
            layer["encoder_decoder_attention"]["query"]["kernel"],
            input_dim,
            attention_shape,
        )
        torch_dict[
            f"decoder.layers.{layer_idx}.encoder_decoder_attention.key_proj.kernel"
        ] = unflatten_kernel(
            layer["encoder_decoder_attention"]["key"]["kernel"],
            input_dim,
            attention_shape,
        )
        torch_dict[
            f"decoder.layers.{layer_idx}.encoder_decoder_attention.value_proj.kernel"
        ] = unflatten_kernel(
            layer["encoder_decoder_attention"]["value"]["kernel"],
            input_dim,
            attention_shape,
        )
        torch_dict[
            f"decoder.layers.{layer_idx}.encoder_decoder_attention.out_proj.kernel"
        ] = unflatten_kernel(
            layer["encoder_decoder_attention"]["out"]["kernel"],
            attention_shape,
            input_dim,
        )

        # Layer norms
        torch_dict[
            f"decoder.layers.{layer_idx}.pre_self_attention_layer_norm.scale"
        ] = torch.tensor(layer["pre_self_attention_layer_norm"]["scale"])
        torch_dict[
            f"decoder.layers.{layer_idx}.pre_cross_attention_layer_norm.scale"
        ] = torch.tensor(layer["pre_cross_attention_layer_norm"]["scale"])
        torch_dict[f"decoder.layers.{layer_idx}.pre_mlp_layer_norm.scale"] = (
            torch.tensor(layer["pre_mlp_layer_norm"]["scale"])
        )

        # MLP
        mlp_shape = (config.mlp_dim,)
        if "wi_0" in layer["mlp"]:
            torch_dict[f"decoder.layers.{layer_idx}.mlp.dense_layers.wi_0.kernel"] = (
                unflatten_kernel(layer["mlp"]["wi_0"]["kernel"], input_dim, mlp_shape)
            )
            torch_dict[f"decoder.layers.{layer_idx}.mlp.dense_layers.wi_1.kernel"] = (
                unflatten_kernel(layer["mlp"]["wi_1"]["kernel"], input_dim, mlp_shape)
            )
        else:
            torch_dict[f"decoder.layers.{layer_idx}.mlp.dense_layers.wi.kernel"] = (
                unflatten_kernel(layer["mlp"]["wi"]["kernel"], input_dim, mlp_shape)
            )
        torch_dict[f"decoder.layers.{layer_idx}.mlp.wo.kernel"] = unflatten_kernel(
            layer["mlp"]["wo"]["kernel"], mlp_shape, input_dim
        )

    # Decoder specific layers
    torch_dict["decoder.token_embedder.embedding"] = torch.tensor(
        params["decoder"]["token_embedder"]["embedding"]
    )
    torch_dict["decoder.decoder_norm.scale"] = torch.tensor(
        params["decoder"]["decoder_norm"]["scale"]
    )

    # Handle logits dense if present
    if "logits_dense" in params["decoder"]:
        vocab_shape = (config.vocab_size,)
        torch_dict["decoder.logits_dense.kernel"] = unflatten_kernel(
            params["decoder"]["logits_dense"]["kernel"], (config.emb_dim,), vocab_shape
        )

    return torch_dict

ckpt_path = "checkpoints/mt3/checkpoint_0"
t5x_params = checkpoints.load_t5x_checkpoint(ckpt_path)
jax_params = {"params": t5x_params["target"], "state": t5x_params["state"]}
torch_params = convert_params_to_torch(jax_params, config)
torch.save(
    torch_params,
    "checkpoints/mt3/mt3_torch_format.pt",
)