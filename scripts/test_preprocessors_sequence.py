import numpy as np
import seqio
import t5
import tensorflow as tf
import torch
from utils import spectrograms, vocabularies
from utils import preprocessors as tf_preprocessors
from utils.preprocessors_torch import (
    tokenize_and_append_eos,
    tokenize_guitarset_example,
    add_unique_id,
    pad_notesequence_array,
    add_dummy_targets,
    compute_spectrograms,
    handle_too_long,
    split_tokens_to_inputs_length,
)
from utils.utils import TaskFeature, load_test_dataset


def test_preprocessing_chain():
    """Test full preprocessing chain matching eval_script.py sequence."""

    # Configure preprocessing
    spectrogram_config = spectrograms.SpectrogramConfig()
    vocab_config = vocabularies.VocabularyConfig()
    codec = vocabularies.build_codec(vocab_config)
    onsets_only = False
    include_ties = True

    # Add output features and sequence length configs for handle_too_long
    # vocabulary needs to be a seqio.vocabularies.PassThroughVocabulary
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

    # Load test data
    data_path = "dummy_datasets/guitarset/train_small.tfrecord-00000-of-00019"
    tf_dataset = load_test_dataset(data_path)

    # Convert to list for PyTorch processing
    torch_dataset = []
    for record in tf_dataset:
        torch_dataset.append({key: record[key].numpy() for key in record.keys()})

    print("Testing TensorFlow preprocessing chain...")
    # Apply TensorFlow preprocessing chain matching eval_script.py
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

    # Convert to list for comparison
    tf_results = list(tf_processed)

    print("Testing PyTorch preprocessing chain...")
    # Apply PyTorch preprocessing chain
    torch_processed = tokenize_guitarset_example(
        torch_dataset,
        spectrogram_config=spectrogram_config,
        codec=codec,
        is_training_data=False,
        onsets_only=onsets_only,
        include_ties=include_ties,
    )
    torch_processed = add_unique_id(torch_processed)
    torch_processed = [pad_notesequence_array(ex) for ex in torch_processed]
    # Add split_tokens step
    all_splits = []
    for ex in torch_processed:
        splits = split_tokens_to_inputs_length(
            ex,
            sequence_length=sequence_length,
            output_features=output_features,  # Add output_features parameter
            feature_key="inputs",
            additional_feature_keys=["input_times", "sequence"],
            passthrough_feature_keys=["unique_id"],
        )
        all_splits.extend(splits)
    torch_processed = all_splits

    torch_processed = [add_dummy_targets(ex) for ex in torch_processed]
    torch_processed = [
        compute_spectrograms(ex, spectrogram_config) for ex in torch_processed
    ]
    # change torch_processed[i]["inputs"] from tensorflo to torch
    torch_processed = [
        {
            key: torch.tensor(value.numpy()) if key == "inputs" else value
            for key, value in ex.items()
        }
        for ex in torch_processed
    ]
    torch_processed = [
        handle_too_long(
            ex,
            sequence_length=sequence_length,
            output_features=output_features,
            skip=False,
        )
        for ex in torch_processed
    ]
    torch_processed = [
        tokenize_and_append_eos(
            ex, output_features=output_features, copy_pretokenized=False
        )
        for ex in torch_processed
    ]

    print("Comparing results...")
    # Compare results
    assert len(tf_results) == len(
        torch_processed
    ), f"Different number of examples: TF={len(tf_results)}, Torch={len(torch_processed)}"

    for i, (tf_ex, torch_ex) in enumerate(zip(tf_results, torch_processed)):
        print(f"\nChecking example {i}...")

        # Check all important fields
        for key in ["inputs", "input_times", "targets"]:

            if key not in tf_ex or key not in torch_ex:
                #
                print(f"Key {key} missing from one of the outputs")
                continue

            tf_value = tf_ex[key].numpy()
            torch_value = torch_ex[key].numpy()

            if not tf_value.shape == torch_value.shape:
                print(f"Shape mismatch for {key}:")
                print(f"TF: {tf_value.shape}, Torch: {torch_value.shape}")
                continue

            # Handle empty arrays
            if tf_value.size == 0 and torch_value.size == 0:
                print(f"{key}: OK (empty arrays)")
                continue
            elif tf_value.size == 0 or torch_value.size == 0:
                print(f"{key}: Mismatch - one array is empty while the other is not")
                continue

            # use allclose and print norm of difference and norm of values
            if not np.allclose(tf_value, torch_value, atol=0.5e-2):
                print(f"Mismatch in {key}:")
                print(f"Max difference: {np.max(np.abs(tf_value - torch_value))}")
                print(f"Norm of difference: {np.linalg.norm(tf_value - torch_value)}")
                print(f"Norm of tf values: {np.linalg.norm(tf_value)}")
                print(f"Norm of torch values: {np.linalg.norm(torch_value)}")
            else:
                print(f"{key}: OK")


if __name__ == "__main__":
    test_preprocessing_chain()
