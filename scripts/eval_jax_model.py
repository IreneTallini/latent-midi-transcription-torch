from functools import partial
import seqio
import t5
import jax
import jax.numpy as jnp
import tensorflow as tf
import flax
from utils import (
    spectrograms,
    vocabularies,
)
from jax_legacy_model.network import Transformer, T5Config
from jax_legacy_model.models import (
    ContinuousInputsEncDecFeatureConverter,
)
from jax_legacy_model.model import network, spectrograms
from mt3.models import ContinuousInputsEncoderDecoderModel
from t5x import adafactor
import numpy as np
from t5x import checkpoints

from utils.utils import load_test_dataset, postprocess
from utils import preprocessors as tf_preprocessors
from jax_utils.note_sequences import NoteEncodingSpec
from utils.metric_computation_isolated import actual_compute
import tensorflow_datasets as tfds



class TFRecordDataset:
    def __init__(self, tfrecord_path):
        self.tfrecord_path = tfrecord_path
        self.dataset = list(tf.data.TFRecordDataset([tfrecord_path]))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        # Parse TFRecord example
        example = tf.train.Example()
        example.ParseFromString(self.dataset[idx].numpy())
        # Extract features as NumPy arrays
        features = {
            "input_times": np.array(example.features.feature["input_times"].float_list.value),
            "input_values": np.array(example.features.feature["input_values"].float_list.value),
            "targets": np.array(example.features.feature["targets"].int64_list.value),
            "unique_id": example.features.feature["unique_id"].bytes_list.value[0].decode(),
            "ref_ns": example.features.feature["ref_ns"].bytes_list.value[0],
        }
        return features


def evaluate_model():
    # Configuration

    # Dataset setup
    tfrecord_path = "dummy_datasets/guitarset/train_small.tfrecord-00000-of-00019"
    tf_dataset = load_test_dataset(tfrecord_path)

    spectrogram_config = spectrograms.SpectrogramConfig()
    vocab_config = vocabularies.VocabularyConfig()
    codec = vocabularies.build_codec(vocab_config)
    onsets_only = False
    include_ties = True
    vocabulary_inputs = seqio.vocabularies.PassThroughVocabulary(0)
    vocabulary_targets = vocabularies.vocabulary_from_codec(codec)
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
    sequence_length = {"inputs": 2048, "targets": 1024}

    # Convert python data to a proper tf.data.Dataset
    # ds = tf.data.Dataset.from_generator(
    #     lambda: (x for x in tf_dataset),
    #     output_signature={
    #         'sequence': tf.io.FixedLenFeature([], dtype=tf.string),
    #         'audio': tf.io.FixedLenFeature([], dtype=tf.string),
    #         'velocity_range': tf.io.FixedLenFeature([], dtype=tf.string),
    #         'id': tf.io.FixedLenFeature([], dtype=tf.string)
    #     }
    # )

    # Apply your preprocessor steps on ds
    ds = tf_preprocessors.tokenize_guitarset_example(
        tf_dataset,
        spectrogram_config=spectrogram_config,
        codec=codec,
        is_training_data=False,
        onsets_only=onsets_only,
        include_ties=include_ties,
    )
    ds = tf_preprocessors.add_unique_id(ds)
    ds = tf_preprocessors.pad_notesequence_array(ds)
    # Add split_tokens step for TF with required arguments
    ds = t5.data.preprocessors.split_tokens_to_inputs_length(
        ds,
        sequence_length=sequence_length,
        output_features=output_features,
        feature_key="inputs",
        additional_feature_keys=["input_times", "sequence"],
        passthrough_feature_keys=["unique_id"],
    )
    ds = tf_preprocessors.add_dummy_targets(ds)

    ds = tf_preprocessors.compute_spectrograms(
        ds, spectrogram_config=spectrogram_config
    )

    ds = tf_preprocessors.handle_too_long(
        ds,
        sequence_length=sequence_length,
        output_features=output_features,
        skip=False,
    )

    ds = seqio.preprocessors.tokenize_and_append_eos(
        ds, output_features=output_features, copy_pretokenized=False
    )
    converter = ContinuousInputsEncDecFeatureConverter(pack=False)
    collate_fn = partial(
        converter._convert_features, task_feature_lengths=sequence_length
    )

    # Finally, batch and map collate_fn
    batched_ds = ds.batch(2)
    batched_ds = batched_ds.map(collate_fn)

    # Load JAX checkpoint
    ckpt_path = "checkpoints/mt3/checkpoint_0"
    t5x_params = checkpoints.load_t5x_checkpoint(ckpt_path)
    jax_params = {"params": t5x_params["target"], "state": t5x_params["state"]}

    # Create config first
    config = T5Config(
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

    # Initialize codec and spectrogram config
    vocab_config = vocabularies.VocabularyConfig()
    codec = vocabularies.build_codec(vocab_config)
    spectrogram_config = spectrograms.SpectrogramConfig()
    
    transformer_module = network.Transformer(config=config)

    # Instantiate the model like in eval_script.py
    model = ContinuousInputsEncoderDecoderModel(
        module=transformer_module,
        input_vocabulary=output_features['inputs'].vocabulary,           # Provide the same input vocabulary
        output_vocabulary=output_features['targets'].vocabulary,         # Provide the same output vocabulary
        optimizer_def=adafactor.Adafactor(decay_rate=0.8, step_offset=0),
        input_depth=spectrograms.input_depth(spectrogram_config),
        z_loss=0.0001
    )
    
    # Initialize model variables
    init_key = jax.random.PRNGKey(0)
    dummy_inputs = jnp.zeros((1, 100, spectrograms.input_depth(spectrogram_config)))
    dummy_mask = jnp.ones((1, 100))

    _ = model.module.init(
        init_key,
        encoder_input_tokens=dummy_inputs,  # replaced inputs_embeds
        method=model.module.encode
    )


    # Collect predictions and targets
    predictions = []

    for batch in tfds.as_numpy(batched_ds):
        # Prepare inputs as jnp arrays
        encoder_input_emb = jnp.array(batch["encoder_input_tokens"])
        # Call apply with encoder_input_tokens instead of inputs_embeds
        outputs = model.module.apply(
            jax_params,
            encoder_input_tokens=encoder_input_emb,
            max_length=1024,
            num_beams=2,
            early_stopping=True,
            pad_token_id=0,
            method=model.module.generate
        )

        # Use jnp.pad instead of torch.nn.functional.pad
        padded = jnp.pad(outputs, ((0, 0), (0, 1024 - outputs.shape[1])), constant_values=0)
        predictions.append(np.array(padded))

    predictions = np.concatenate(predictions, axis=0)

    # Calculate metrics
    metrics = actual_compute(
                predictions, tfds.as_numpy(ds), output_features, target_field_name="targets"
            )
    
    # Print results
    print("\nEvaluation Results:")
    for metric_name, value in metrics.items():
        if isinstance(value, (float, np.float32, np.float64)):
            print(f"{metric_name}: {value:.4f}")


if __name__ == "__main__":
    evaluate_model()