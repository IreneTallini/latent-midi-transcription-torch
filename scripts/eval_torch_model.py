from functools import partial
import os
from typing import Mapping
import seqio
import t5
import torch
import tensorflow as tf
from torch.utils.data import Dataset, DataLoader
from jax_utils.metrics import transcription_metrics
from utils import (
    event_codec,
    metrics_utils,
    preprocessors,
    run_length_encoding,
    spectrograms,
    vocabularies,
)
from torch_model.torch_network import T5Config
from torch_model.torch_models import (
    Transformer,
    TransformerConfig,
    ContinuousInputsEncDecFeatureConverter,
)
from jax_legacy_model.model import network
from mt3.models import ContinuousInputsEncoderDecoderModel
from t5x import adafactor
import numpy as np
from t5x import checkpoints

from utils.utils import load_test_dataset, postprocess
from utils import preprocessors as tf_preprocessors
from jax_utils.note_sequences import NoteEncodingSpec
from utils.metric_computation_isolated import actual_compute
import tensorflow_datasets as tfds


class TFRecordDataset(Dataset):
    def __init__(self, tfrecord_path):
        self.tfrecord_path = tfrecord_path
        self.dataset = list(tf.data.TFRecordDataset([tfrecord_path]))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        # Parse TFRecord example
        example = tf.train.Example()
        example.ParseFromString(self.dataset[idx].numpy())

        # Extract features
        features = {
            "input_times": torch.tensor(
                example.features.feature["input_times"].float_list.value
            ),
            "input_values": torch.tensor(
                example.features.feature["input_values"].float_list.value
            ),
            "targets": torch.tensor(
                example.features.feature["targets"].int64_list.value
            ),
            "unique_id": example.features.feature["unique_id"]
            .bytes_list.value[0]
            .decode(),
            "ref_ns": example.features.feature["ref_ns"].bytes_list.value[0],
        }
        return features


def evaluate_model():
    # Configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Dataset setup
    tfrecord_path = "dummy_datasets/guitarset/train.tfrecord-00000-of-00019"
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

    tf_processed = tf_dataset
    tf_processed = tf_preprocessors.tokenize_guitarset_example(
        tf_processed,
        spectrogram_config=spectrogram_config,
        codec=codec,
        is_training_data=False,
        onsets_only=onsets_only,
        include_ties=include_ties,
    )
    tf_processed = tf_preprocessors.add_unique_id(tf_processed)
    tf_processed = tf_preprocessors.pad_notesequence_array(tf_processed)
    # Add split_tokens step for TF with required arguments
    tf_processed = t5.data.preprocessors.split_tokens_to_inputs_length(
        tf_processed,
        sequence_length=sequence_length,
        output_features=output_features,
        feature_key="inputs",
        additional_feature_keys=["input_times", "sequence"],
        passthrough_feature_keys=["unique_id"],
    )
    tf_processed = tf_preprocessors.add_dummy_targets(tf_processed)

    tf_processed = tf_preprocessors.compute_spectrograms(
        tf_processed, spectrogram_config=spectrogram_config
    )

    tf_processed = tf_preprocessors.handle_too_long(
        tf_processed,
        sequence_length=sequence_length,
        output_features=output_features,
        skip=False,
    )

    tf_processed = seqio.preprocessors.tokenize_and_append_eos(
        tf_processed, output_features=output_features, copy_pretokenized=False
    )

    torch_dataset = []
    converter = ContinuousInputsEncDecFeatureConverter(pack=False)
    collate_fn = partial(
        converter._convert_features, task_feature_lengths=sequence_length
    )
    for record in tf_processed:
        torch_dataset.append(
            {
                key: torch.tensor(value.numpy())
                for key, value in record.items()
                if key != "sequence"
            }
        )
    dataloader = DataLoader(
        torch_dataset, batch_size=2, shuffle=False, collate_fn=collate_fn
    )

    # Load JAX checkpoint
    ckpt_path = "checkpoints/mt3/checkpoint_0"
    t5x_params = checkpoints.load_t5x_checkpoint(ckpt_path)

    # Create config first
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
        logits_via_embedding=False,
        bos_token_id=0,
        eos_token_id=1,
        is_encoder_decoder=True,
        pad_token_id=0,
    )

    # Pass config to conversion function
    torch_state_dict = convert_params_to_torch(t5x_params, config)

    # Model setup
    model = Transformer(config=config)
    model.model.load_state_dict(torch_state_dict)
    model = model.to(device)  # Move model to the correct device
    model.eval()
    
    # Collect predictions and targets
    predictions = []

    with torch.no_grad():
        for batch in dataloader:
            encoder_input_emb = torch.stack(
                [ex["encoder_input_tokens"] for ex in batch], dim=0
            ).to(device)
            # Create attention mask for padding (assuming 0 means padding)
            attention_mask = (encoder_input_emb.sum(dim=-1) != 0).float().to(device)

            # Model forward pass with attention mask
            outputs = model.generate(
                inputs_embeds=encoder_input_emb,
                attention_mask=attention_mask,
                max_length=1024,
                num_beams=2,
                early_stopping=True,
                pad_token_id=0
            )
            # pad output to max_length
            outputs = torch.nn.functional.pad(outputs, (0, 1024 - outputs.shape[1]), value=0)
            
            predictions.append(outputs.detach().cpu().numpy())
    predictions = np.concatenate(predictions, axis=0)

    # Calculate metrics
    metrics = actual_compute(
                predictions, tfds.as_numpy(tf_processed), output_features, target_field_name="targets"
            )
    
    # Print results
    print("\nEvaluation Results:")
    for metric_name, value in metrics.items():
        if isinstance(value, (float, np.float32, np.float64)):
            print(f"{metric_name}: {value:.4f}")


if __name__ == "__main__":
    evaluate_model()
