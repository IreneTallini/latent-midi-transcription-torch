import gc
import seqio
import t5
import t5x
import tensorflow as tf
import jax
import jax.numpy as jnp
from functools import partial
from t5x import adafactor
import numpy as np
from t5x import checkpoints
import matplotlib.pyplot as plt
import pandas as pd
from mt3.tasks import VOCAB_CONFIG_NOVELOCITY


from jax_legacy_model.jax_utils import preprocessors as tf_preprocessors
from mt3.tasks import postprocess
from jax_legacy_model.jax_utils import (
    spectrograms,
    vocabularies,
)
from utils.metric_computation_isolated import actual_compute
from jax_legacy_model.model import network
from mt3.models import ContinuousInputsEncoderDecoderModel
from mt3.models import ContinuousInputsEncDecFeatureConverter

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
spectrogram_config = spectrograms.SpectrogramConfig()
vocab_config = VOCAB_CONFIG_NOVELOCITY
codec = vocabularies.build_codec(vocab_config)
vocab = vocabularies.vocabulary_from_codec(codec)
onsets_only = False
include_ties = True
vocabulary_inputs = seqio.vocabularies.PassThroughVocabulary(0)
vocabulary_targets = vocabularies.vocabulary_from_codec(codec)
sequence_length = {"inputs": 256, "targets": 1024}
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


##############################################################################
# Main script: add task, load dataset, iterate
##############################################################################

if __name__ == "__main__":
    gpus = tf.config.experimental.list_physical_devices('GPU')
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

    # Create config first
    config = network.T5Config(
        vocab_size=1536,
        dtype=jnp.float32,
        emb_dim=512,
        num_heads=6,
        num_encoder_layers=8,
        num_decoder_layers=8,
        head_dim=64,
        mlp_dim=1024,
        mlp_activations=("gelu", "linear"),
        dropout_rate=0.0,
        logits_via_embedding=False,
        # bos_token_id=0,
        # eos_token_id=1,
        # is_encoder_decoder=True,
        # pad_token_id=0,
    )

    transformer_module = network.Transformer(config=config)

    # Instantiate the model like in eval_script.py
    decode_fn = partial(t5x.decoding.beam_search, num_decodes=1)   
    model = ContinuousInputsEncoderDecoderModel(
        module=transformer_module,
        input_vocabulary=output_features[
            "inputs"
        ].vocabulary,  # Provide the same input vocabulary
        output_vocabulary=output_features[
            "targets"
        ].vocabulary,  # Provide the same output vocabulary
        optimizer_def=adafactor.Adafactor(decay_rate=0.8, step_offset=0),
        input_depth=spectrograms.input_depth(spectrogram_config),
        z_loss=0.0001,
        decode_fn=decode_fn,
    )

    # Initialize model variables
    init_key = jax.random.PRNGKey(0)
    dummy_inputs = jnp.zeros((1, 100, spectrograms.input_depth(spectrogram_config)))
    dummy_decoder_input_tokens = jnp.zeros((1, 100), dtype=jnp.int32)
    dummy_decoder_target_tokens = jnp.zeros((1, 100), dtype=jnp.int32)
    dummy_mask = jnp.ones((1, 100))

    _ = model.module.init(
        init_key,
        encoder_input_tokens=dummy_inputs,  # replaced inputs_embeds
        decoder_input_tokens=dummy_decoder_input_tokens,  # replaced inputs_embeds
        decoder_target_tokens=dummy_decoder_target_tokens,  # replaced inputs_embeds
        # method=model.module.encode,
    )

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
    

    for batch in converted_dataset:
        # Convert each TF tensor to a jax.numpy array
        batch_jax = {}
        for k, v in batch.items():
            if isinstance(v, tf.Tensor):
                # Convert TF tensor to NumPy, then to jnp to match T5X expectations
                batch_jax[k] = jnp.array(v.numpy(), dtype=v.dtype.as_numpy_dtype)
            else:
                batch_jax[k] = v

        with jax.disable_jit():
            # implement greedy decoding
            encoder_input_tokens = batch_jax["encoder_input_tokens"]
            # call encoder function inside the model
            encoded = model.module.apply(jax_params, encoder_input_tokens, enable_dropout=False, method=model.module.encode)
            decoder_input_tokens = jnp.array([[0]], dtype=jnp.int32)    
            decoder_target_tokens = batch_jax["decoder_target_tokens"]
            logits = model.module.apply(
                jax_params,
                encoded,
                encoder_input_tokens,  # only needed for masks
                decoder_input_tokens,
                decoder_target_tokens,
                decoder_positions=None,
                enable_dropout=False,
                decode=True,
                max_decode_length=1024,
                method=model.module.decode,
            )
            outputs = jnp.argmax(logits, axis=-1)
            decoder_input_tokens = jnp.concatenate([decoder_input_tokens, outputs], axis=1)
        predictions.append(np.array(outputs))

    predictions = np.concatenate(predictions, axis=0)

    # Calculate metrics
    metrics = actual_compute(
        predictions, batched_dataset, output_features, target_field_name="targets"
    )

    # Print results
    print("\nEvaluation Results:")
    for metric_name, value in metrics.items():
        if isinstance(value, (float, np.float32, np.float64)):
            print(f"{metric_name}: {value:.4f}")
