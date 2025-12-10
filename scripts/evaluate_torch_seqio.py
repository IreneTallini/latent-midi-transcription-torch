import gc
import pickle
import seqio
import t5
import tensorflow as tf
from functools import partial
import numpy as np
from t5x import checkpoints

import torch

from jax_legacy_model.jax_utils.tasks import postprocess, VOCAB_CONFIG_NOVELOCITY
from jax_legacy_model.jax_utils import (
    spectrograms,
    vocabularies,
    preprocessors as tf_preprocessors,
)
from jax_legacy_model.model.models import ContinuousInputsEncDecFeatureConverter

from torch_model.torch_models import TransformerConfig, T5ForConditionalGeneration
from utils.metric_computation_isolated import actual_compute


##############################################################################
# Mock or minimal versions of required definitions
##############################################################################


class DatasetConfig:
    def __init__(self, name, paths, features, train_split, train_eval_split):
        self.name = name
        self.paths = paths  # Dict[split, filepattern]
        self.features = features  # Dict[str, tf.io.FixedLenFeature or similar]
        self.train_split = train_split
        self.train_eval_split = train_eval_split


##############################################################################
# Example GuitarSet dataset configuration (dummy paths)
##############################################################################

GUITARSET_CONFIG = DatasetConfig(
    name="guitarset",
    paths={
        "train": "dummy_datasets/guitarset/train_small.tfrecord-00000-of-00019",
        "eval": "dummy_datasets/guitarset/train_small.tfrecord-00000-of-00019",
    },
    features={
        "sequence": tf.io.FixedLenFeature([], dtype=tf.string),
        "audio": tf.io.FixedLenFeature([], dtype=tf.string),
        "velocity_range": tf.io.FixedLenFeature([], dtype=tf.string),
        "id": tf.io.FixedLenFeature([], dtype=tf.string),
    },
    train_split="train",
    train_eval_split="eval",
)

##############################################################################
# Register the GuitarSet task
##############################################################################
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
spectrogram_config = spectrograms.SpectrogramConfig()
vocab_config = VOCAB_CONFIG_NOVELOCITY
codec = vocabularies.build_codec(vocab_config)
vocab = vocabularies.vocabulary_from_codec(codec)
onsets_only = False
include_ties = True
vocabulary_inputs = seqio.vocabularies.PassThroughVocabulary(0)
vocabulary_targets = vocabularies.vocabulary_from_codec(codec)
sequence_length = {"inputs": 100, "targets": 1024}
output_features = {
    "inputs": seqio.ContinuousFeature(
        add_eos=False,
        vocabulary=vocabulary_inputs,
        required=True,
        dtype=tf.float32,
        rank=2,
    ),
    "targets": seqio.Feature(
        add_eos=True,
        vocabulary=vocabulary_targets,
        required=True,
        dtype=tf.int32,
        rank=1,
    ),
}


def add_guitarset_task_to_registry():
    seqio.TaskRegistry.add(
        name="guitarset_notes_ties",
        source=seqio.TFExampleDataSource(
            split_to_filepattern=GUITARSET_CONFIG.paths,
            feature_description=GUITARSET_CONFIG.features,
        ),
        output_features=output_features,
        preprocessors=[
            partial(
                tf_preprocessors.tokenize_guitarset_example,
                spectrogram_config=spectrogram_config,
                codec=codec,
                is_training_data=True,
                onsets_only=onsets_only,
                include_ties=include_ties,
            ),
            tf_preprocessors.add_unique_id,
            tf_preprocessors.pad_notesequence_array,
            partial(
                t5.data.preprocessors.split_tokens_to_inputs_length,
                sequence_length=sequence_length,
                output_features=output_features,
                feature_key="inputs",
                additional_feature_keys=["input_times", "sequence"],
                passthrough_feature_keys=["unique_id"],
            ),
            tf_preprocessors.add_dummy_targets,
            partial(
                tf_preprocessors.compute_spectrograms,
                spectrogram_config=spectrogram_config,
            ),
            partial(
                tf_preprocessors.handle_too_long, skip=False
            ),  # Change skip=False to skip=True
            partial(
                seqio.preprocessors.tokenize_and_append_eos, copy_pretokenized=False
            ),
        ],
        postprocess_fn=partial(postprocess, codec=codec),
        metric_fns=[],
    )


############################################################################
# Conversion function from JAX to PyTorch
##############################################################################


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


##############################################################################
# Main script: add task, load dataset, iterate
##############################################################################


if __name__ == "__main__":
    gpus = tf.config.experimental.list_physical_devices("GPU")
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)
    # Register the GuitarSet task
    add_guitarset_task_to_registry()

    # Fetch the task by name
    guitarset_task = seqio.get_mixture_or_task("guitarset_notes_ties")

    # Create a dataset from the task
    converter = ContinuousInputsEncDecFeatureConverter(pack=False)

    # Load JAX checkpoint
    ckpt_path = "checkpoints/mt3/checkpoint_0"
    t5x_params = checkpoints.load_t5x_checkpoint(ckpt_path)
    jax_params = {"params": t5x_params["target"], "state": t5x_params["state"]}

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

    # Pass config to conversion function
    torch_state_dict = convert_params_to_torch(t5x_params, config)
    del t5x_params, jax_params
    # clean gpu and cpu memory
    torch.cuda.empty_cache()
    gc.collect()

    # Model setup
    model = T5ForConditionalGeneration(config=config)
    model.load_state_dict(torch_state_dict)
    model = model.to(device)  # Move model to the correct device
    model.eval()
    # Collect predictions and targets
    predictions = []

    batched_dataset = guitarset_task.get_dataset(
        sequence_length=sequence_length,
        split="train",
        shuffle=False,
        num_epochs=1,
        shard_info=None,
        use_cached=False,
    )
    converted_dataset = converter(
        batched_dataset, task_feature_lengths=sequence_length
    ).batch(1)

    for i, batch in enumerate(converted_dataset):
        print(f"Processing batch {i}")
        encoder_input_emb = torch.tensor(
            batch["encoder_input_tokens"].numpy(), device=device
        )

        # Model forward pass with attention mask
        outputs = model.generate(
            inputs_embeds=encoder_input_emb,
            max_length=1024,
            num_beams=1,
            early_stopping=False,
            pad_token_id=0,
        )
        # pad output to max_length
        outputs = torch.nn.functional.pad(
            outputs[:, 1:],
            (0, sequence_length["targets"] - outputs.shape[1] + 1),
            value=0,
        )

        predictions.append(outputs.detach().cpu().numpy())

    predictions = np.concatenate(predictions, axis=0)

    # Calculate metrics
    # delete everything is not needed for metric computation from gpu and cpu memory
    # del torch_state_dict, model
    # torch.cuda.empty_cache()
    # gc.collect()
    metrics = actual_compute(
        predictions, batched_dataset, output_features, target_field_name="targets"
    )

    # Print results
    print("\nEvaluation Results:")
    for metric_name, value in metrics.items():
        if isinstance(value, (float, np.float32, np.float64)):
            print(f"{metric_name}: {value:.4f}")
