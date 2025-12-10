import numpy as np
import yaml
import torch
from jax_legacy_model.jax_utils.event_codec import Codec, EventRange
from jax_legacy_model.jax_utils import metrics_utils
import note_seq
import jax.numpy as jnp
import seaborn as sns
import matplotlib.pyplot as plt
import tensorflow as tf

### PARAMETER CONVERSION FUNCTIONS ###
def convert_jax_params_to_torch_params(jax_model, config):
    """
    Converts JAX model parameters to PyTorch format.

    Args:
        jax_model (dict): JAX model parameters from checkpoint
        config (T5Config): Model configuration with architecture details

    Returns:
        dict: PyTorch state dict
    """
    torch_dict = {}
    params = jax_model["target"]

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


def convert_torch_params_to_jax_params(state_dict):
    """
    Converts a PyTorch state_dict to a JAX-compatible dictionary, keeping the same key names.

    Args:
        state_dict (dict): PyTorch state_dict.

    Returns:
        dict: JAX-compatible dictionary.
    """
    jax_dict = {}
    for key, value in state_dict.items():
        if isinstance(value, torch.Tensor):
            jax_key = key.replace(".", "/")
            jax_dict[jax_key] = jnp.array(value.detach().cpu().numpy())
        elif isinstance(value, dict):
            jax_dict[key] = convert_torch_params_to_jax_params(value)
        else:
            raise ValueError(f"Unsupported type {type(value)} for key {key}")
    return {"params": jax_dict}


def convert_t5x_to_hf_checkpoint(t5x_checkpoint, config):
    hf_weights = {}
    split_mlp_wi = "wi_0" in t5x_checkpoint["target"]["encoder"]["layers_0"]["mlp"]

    # Encoder
    for layer_index in range(config.num_layers):
        layer_name = f"layers_{str(layer_index)}"

        # Self-Attention
        hf_weights[f"encoder.block.{layer_index}.layer.0.SelfAttention.k.weight"] = (
            torch.tensor(
                t5x_checkpoint["target"]["encoder"][layer_name]["attention"]["key"][
                    "kernel"
                ].T
            )
        )
        hf_weights[f"encoder.block.{layer_index}.layer.0.SelfAttention.o.weight"] = (
            torch.tensor(
                t5x_checkpoint["target"]["encoder"][layer_name]["attention"]["out"][
                    "kernel"
                ].T
            )
        )
        hf_weights[f"encoder.block.{layer_index}.layer.0.SelfAttention.q.weight"] = (
            torch.tensor(
                t5x_checkpoint["target"]["encoder"][layer_name]["attention"]["query"][
                    "kernel"
                ].T
            )
        )
        hf_weights[f"encoder.block.{layer_index}.layer.0.SelfAttention.v.weight"] = (
            torch.tensor(
                t5x_checkpoint["target"]["encoder"][layer_name]["attention"]["value"][
                    "kernel"
                ].T
            )
        )

        # Layer Normalization
        hf_weights[f"encoder.block.{layer_index}.layer.0.layer_norm.weight"] = (
            torch.tensor(
                t5x_checkpoint["target"]["encoder"][layer_name][
                    "pre_attention_layer_norm"
                ]["scale"]
            )
        )

        # MLP
        if split_mlp_wi:
            hf_weights[
                f"encoder.block.{layer_index}.layer.1.DenseReluDense.wi_0.weight"
            ] = torch.tensor(
                t5x_checkpoint["target"]["encoder"][layer_name]["mlp"]["wi_0"][
                    "kernel"
                ].T
            )
            hf_weights[
                f"encoder.block.{layer_index}.layer.1.DenseReluDense.wi_1.weight"
            ] = torch.tensor(
                t5x_checkpoint["target"]["encoder"][layer_name]["mlp"]["wi_1"][
                    "kernel"
                ].T
            )
        else:
            hf_weights[
                f"encoder.block.{layer_index}.layer.1.DenseReluDense.wi.weight"
            ] = torch.tensor(
                t5x_checkpoint["target"]["encoder"][layer_name]["mlp"]["wi"]["kernel"].T
            )

        hf_weights[f"encoder.block.{layer_index}.layer.1.DenseReluDense.wo.weight"] = (
            torch.tensor(
                t5x_checkpoint["target"]["encoder"][layer_name]["mlp"]["wo"]["kernel"].T
            )
        )
        hf_weights[f"encoder.block.{layer_index}.layer.1.layer_norm.weight"] = (
            torch.tensor(
                t5x_checkpoint["target"]["encoder"][layer_name]["pre_mlp_layer_norm"][
                    "scale"
                ]
            )
        )

    # Encoder final layer norm
    hf_weights["encoder.final_layer_norm.weight"] = torch.tensor(
        t5x_checkpoint["target"]["encoder"]["encoder_norm"]["scale"]
    )

    # Decoder
    for layer_index in range(config.num_decoder_layers):
        layer_name = f"layers_{str(layer_index)}"

        # Self-Attention
        hf_weights[f"decoder.block.{layer_index}.layer.0.SelfAttention.k.weight"] = (
            torch.tensor(
                t5x_checkpoint["target"]["decoder"][layer_name]["self_attention"][
                    "key"
                ]["kernel"].T
            )
        )
        hf_weights[f"decoder.block.{layer_index}.layer.0.SelfAttention.o.weight"] = (
            torch.tensor(
                t5x_checkpoint["target"]["decoder"][layer_name]["self_attention"][
                    "out"
                ]["kernel"].T
            )
        )
        hf_weights[f"decoder.block.{layer_index}.layer.0.SelfAttention.q.weight"] = (
            torch.tensor(
                t5x_checkpoint["target"]["decoder"][layer_name]["self_attention"][
                    "query"
                ]["kernel"].T
            )
        )
        hf_weights[f"decoder.block.{layer_index}.layer.0.SelfAttention.v.weight"] = (
            torch.tensor(
                t5x_checkpoint["target"]["decoder"][layer_name]["self_attention"][
                    "value"
                ]["kernel"].T
            )
        )

        # Layer Normalization
        hf_weights[f"decoder.block.{layer_index}.layer.0.layer_norm.weight"] = (
            torch.tensor(
                t5x_checkpoint["target"]["decoder"][layer_name][
                    "pre_self_attention_layer_norm"
                ]["scale"]
            )
        )

        # Encoder-Decoder Attention
        hf_weights[f"decoder.block.{layer_index}.layer.1.EncDecAttention.k.weight"] = (
            torch.tensor(
                t5x_checkpoint["target"]["decoder"][layer_name][
                    "encoder_decoder_attention"
                ]["key"]["kernel"].T
            )
        )
        hf_weights[f"decoder.block.{layer_index}.layer.1.EncDecAttention.o.weight"] = (
            torch.tensor(
                t5x_checkpoint["target"]["decoder"][layer_name][
                    "encoder_decoder_attention"
                ]["out"]["kernel"].T
            )
        )
        hf_weights[f"decoder.block.{layer_index}.layer.1.EncDecAttention.q.weight"] = (
            torch.tensor(
                t5x_checkpoint["target"]["decoder"][layer_name][
                    "encoder_decoder_attention"
                ]["query"]["kernel"].T
            )
        )
        hf_weights[f"decoder.block.{layer_index}.layer.1.EncDecAttention.v.weight"] = (
            torch.tensor(
                t5x_checkpoint["target"]["decoder"][layer_name][
                    "encoder_decoder_attention"
                ]["value"]["kernel"].T
            )
        )

        # Layer Normalization
        hf_weights[f"decoder.block.{layer_index}.layer.1.layer_norm.weight"] = (
            torch.tensor(
                t5x_checkpoint["target"]["decoder"][layer_name][
                    "pre_cross_attention_layer_norm"
                ]["scale"]
            )
        )

        # MLP
        if split_mlp_wi:
            hf_weights[
                f"decoder.block.{layer_index}.layer.2.DenseReluDense.wi_0.weight"
            ] = torch.tensor(
                t5x_checkpoint["target"]["decoder"][layer_name]["mlp"]["wi_0"][
                    "kernel"
                ].T
            )
            hf_weights[
                f"decoder.block.{layer_index}.layer.2.DenseReluDense.wi_1.weight"
            ] = torch.tensor(
                t5x_checkpoint["target"]["decoder"][layer_name]["mlp"]["wi_1"][
                    "kernel"
                ].T
            )
        else:
            hf_weights[
                f"decoder.block.{layer_index}.layer.2.DenseReluDense.wi.weight"
            ] = torch.tensor(
                t5x_checkpoint["target"]["decoder"][layer_name]["mlp"]["wi"]["kernel"].T
            )

        hf_weights[f"decoder.block.{layer_index}.layer.2.DenseReluDense.wo.weight"] = (
            torch.tensor(
                t5x_checkpoint["target"]["decoder"][layer_name]["mlp"]["wo"]["kernel"].T
            )
        )
        hf_weights[f"decoder.block.{layer_index}.layer.2.layer_norm.weight"] = (
            torch.tensor(
                t5x_checkpoint["target"]["decoder"][layer_name]["pre_mlp_layer_norm"][
                    "scale"
                ]
            )
        )

    # Decoder final layer norm
    hf_weights["decoder.final_layer_norm.weight"] = torch.tensor(
        t5x_checkpoint["target"]["decoder"]["decoder_norm"]["scale"]
    )

    # Token Embeddings
    hf_weights["shared.weight"] = torch.tensor(
        t5x_checkpoint["target"]["decoder"]["token_embedder"]["embedding"]
    )

    # LM Head (only in v1.1 checkpoints)
    if "logits_dense" in t5x_checkpoint["target"]["decoder"]:
        hf_weights["lm_head.weight"] = torch.tensor(
            t5x_checkpoint["target"]["decoder"]["logits_dense"]["kernel"].T
        )

    return hf_weights


def write_param_structure_to_file(params, file_path, indent=0):
    """
    Recursively writes the structure of the JAX params dictionary to a file,
    handling objects that may not have a `shape` attribute.

    Args:
        params (dict): The model parameters dictionary.
        file_path (str): Path to the output file.
        indent (int): The indentation level for nested structures.
    """
    with open(file_path, "w") as f:
        _write_param_structure(params, f, indent)


def _write_param_structure(params, file, indent=0):
    """
    Helper function to recursively write the structure of JAX params to a file.

    Args:
        params (dict): The model parameters dictionary.
        file (file object): The file object to write to.
        indent (int): The indentation level for nested structures.
    """
    for key, value in params.items():
        prefix = " " * indent
        if isinstance(value, dict):
            file.write(f"{prefix}{key}:\n")
            _write_param_structure(value, file, indent + 2)
        else:
            # Check if the value has a `shape` attribute, otherwise display the type
            shape_info = getattr(value, "shape", str(type(value)))
            file.write(f"{prefix}{key}: {shape_info}\n")


def read_yaml(file_path):
    with open(file_path, "r") as file:
        return yaml.safe_load(file)


def are_dicts_equal(dict1, dict2):
    """
    Compares two dictionaries and prints differences.

    Args:
        dict1 (dict): The first dictionary to compare.
        dict2 (dict): The second dictionary to compare.

    Returns:
        bool: True if dictionaries are equal, False otherwise.
    """
    differences = []

    def compare_dicts(dict1, dict2, path=""):
        if isinstance(dict1, dict) and isinstance(dict2, dict):
            for key in dict1.keys() | dict2.keys():
                if key in dict1 and key in dict2:
                    compare_dicts(dict1[key], dict2[key], path + "/" + key)
                elif key in dict1:
                    differences.append(f"Key {path}/{key} only in first dictionary")
                else:
                    differences.append(f"Key {path}/{key} only in second dictionary")
        elif dict1 != dict2:
            differences.append(f"Difference at {path}: {dict1} != {dict2}")

    compare_dicts(dict1, dict2)
    for diff in differences:
        print(diff)
    return len(differences) == 0


### MODEL UTILS ###
# defaults for vocabulary config
DEFAULT_STEPS_PER_SECOND = 100
DEFAULT_MAX_SHIFT_SECONDS = 10
DEFAULT_NUM_VELOCITY_BINS = 127


class VocabularyConfig:
    """Vocabulary configuration parameters."""

    steps_per_second: int = DEFAULT_STEPS_PER_SECOND
    max_shift_seconds: int = DEFAULT_MAX_SHIFT_SECONDS
    num_velocity_bins: int = DEFAULT_NUM_VELOCITY_BINS

    @property
    def abbrev_str(self):
        s = ""
        if self.steps_per_second != DEFAULT_STEPS_PER_SECOND:
            s += "ss%d" % self.steps_per_second
        if self.max_shift_seconds != DEFAULT_MAX_SHIFT_SECONDS:
            s += "ms%d" % self.max_shift_seconds
        if self.num_velocity_bins != DEFAULT_NUM_VELOCITY_BINS:
            s += "vb%d" % self.num_velocity_bins
        return s


def build_codec(vocab_config: VocabularyConfig):
    """Build event codec."""
    event_ranges = [
        EventRange("pitch", note_seq.MIN_MIDI_PITCH, note_seq.MAX_MIDI_PITCH),
        # velocity bin 0 is used for note-off
        EventRange("velocity", 0, vocab_config.num_velocity_bins),
        # used to indicate that a pitch is present at the beginning of a segment
        # (only has an "off" event as when using ties all pitch events until the
        # "tie" event belong to the tie section)
        EventRange("tie", 0, 0),
        EventRange("program", note_seq.MIN_MIDI_PROGRAM, note_seq.MAX_MIDI_PROGRAM),
        EventRange("drum", note_seq.MIN_MIDI_PITCH, note_seq.MAX_MIDI_PITCH),
    ]

    return Codec(
        max_shift_steps=(
            vocab_config.steps_per_second * vocab_config.max_shift_seconds
        ),
        steps_per_second=vocab_config.steps_per_second,
        event_ranges=event_ranges,
    )

### I/0 UTILS ###
def plot_matrix(matrix, title="Matrix Heatmap", filename="matrix_heatmap.png"):
    # Convert matrix to numpy array if it's a tensor
    if isinstance(matrix, torch.Tensor):
        matrix = matrix.detach().cpu().numpy()
    # Convert matrix to numpy array if it's a JAX array
    if isinstance(matrix, jnp.ndarray):
        matrix = np.array(matrix)
    # Create a heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(matrix, cmap="viridis")
    plt.title(title)
    plt.xlabel("Features")
    plt.ylabel("Time Steps")
    plt.savefig(filename)
    plt.close()


def save_output_to_midi(indexed_midi_filename, predictions, codec, encoding_spec):
    def postprocess(tokens):
        return {
            "est_tokens": tokens,
            "start_time": 0.0,
            # Internal MT3 code expects raw inputs, not used here.
            "raw_inputs": [],
        }

    predictions = postprocess(predictions)
    result_ns = metrics_utils.event_predictions_to_ns(
        [predictions],
        codec=codec,
        encoding_spec=encoding_spec,
    )
    midi = result_ns["est_ns"]

    note_seq.sequence_proto_to_midi_file(midi, indexed_midi_filename)


def save_heatmap(matrix_2d, path_with_png_ext, title):
    # Save heatmap of batch["encoder_input_tokens"][0]
    plt.figure(figsize=(10, 8))
    plt.imshow(matrix_2d, aspect="auto", cmap="viridis")
    plt.colorbar()
    plt.title(title)
    plt.savefig(path_with_png_ext)
    plt.close()


def load_test_dataset(data_path):

    # Parse TF Example messages
    feature_description = {
        "id": tf.io.FixedLenFeature([], tf.string),
        "sequence": tf.io.FixedLenFeature([], tf.string),
        "audio": tf.io.FixedLenFeature([], tf.string),
    }

    def parse_tf_example(example_proto):
        return tf.io.parse_single_example(example_proto, feature_description)

    tf_dataset = tf.data.TFRecordDataset(data_path).map(parse_tf_example)
    return tf_dataset

### CASTING UTILS ###
def ensure_is_numpy(array):
    if not isinstance(array, np.ndarray):
        # first detach from gpu if necessary
        if isinstance(array, torch.Tensor):
            array = array.detach().cpu().numpy()
        elif isinstance(array, tf.Tensor):
            array = array.numpy()
        else:
            raise ValueError(f"Expected torch of tf array, got {type(array)}")
    return array


def ensure_is_torch(array, device):
    if not isinstance(array, torch.Tensor):
        array = ensure_is_numpy(array)
        array = torch.tensor(array, device=device, dtype=torch.float32)
    return array
