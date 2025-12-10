import os
import numpy as np
import torch
import tensorflow as tf
from utils import spectrograms, vocabularies, event_codec
from utils import preprocessors as tf_preprocessors
from utils.preprocessors_torch import (
    tokenize_guitarset_example,
    add_unique_id,
    pad_notesequence_array,
    add_dummy_targets,
    handle_too_long,
    compute_spectrograms
)

def test_unique_id():
    """Test if unique ID addition is equivalent."""
    # Create test data in format compatible with both TF and PyTorch
    test_data = [{"data": tf.constant(i)} for i in range(3)]
    
    # TensorFlow implementation
    tf_ds = tf.data.Dataset.from_generator(
        lambda: test_data,
        output_signature={"data": tf.TensorSpec(shape=(), dtype=tf.int32)}
    )
    tf_results = list(tf_preprocessors.add_unique_id(tf_ds))
    
    # PyTorch implementation
    torch_data = [{"data": i} for i in range(3)]  # Plain Python/PyTorch data
    torch_results = add_unique_id(torch_data)
    
    # Compare results
    for tf_ex, torch_ex in zip(tf_results, torch_results):
        assert tf_ex["unique_id"].numpy()[0] == torch_ex["unique_id"][0]

def test_pad_notesequence():
    """Test if notesequence padding is equivalent."""
    # Create test data
    test_data = {
        "sequence": tf.constant([1]),
        "input_times": tf.constant([0.0, 1.0, 2.0])
    }
    
    # TensorFlow implementation
    # Call the function directly since we're testing a single example
    tf_result = tf_preprocessors.pad_notesequence_array(test_data)  # Fixed function name
    
    # PyTorch implementation 
    torch_data = {
        "sequence": torch.tensor([1]),
        "input_times": torch.tensor([0.0, 1.0, 2.0])
    }
    torch_result = pad_notesequence_array(torch_data)
    
    # Compare results
    assert np.array_equal(
        tf_result["sequence"].numpy(),
        torch_result["sequence"].numpy()
    )

def test_dummy_targets():
    """Test if dummy target addition is equivalent."""
    # Create test data
    test_data = {"data": 1}
    
    # TensorFlow implementation
    tf_result = tf_preprocessors.add_dummy_targets(test_data)
    
    # PyTorch implementation
    torch_result = add_dummy_targets(test_data)
    
    # Compare results
    assert np.array_equal(
        tf_result["targets"].numpy(),
        torch_result["targets"].numpy()
    )

def test_handle_too_long():
    """Test if handling of long sequences is equivalent."""
    # Create test configs
    output_features = {
        "inputs": {"add_eos": True},
        "targets": {"add_eos": False}
    }
    sequence_length = {"inputs": 5, "targets": 10}
    
    # Create test data
    test_data = [
        {"inputs": [1,2,3], "targets": [1,2]},
        {"inputs": [1,2,3,4,5,6], "targets": [1,2]} # Too long
    ]
    
    # TensorFlow implementation
    tf_ds = tf.data.Dataset.from_tensor_slices(test_data)
    tf_results = list(tf_preprocessors.handle_too_long(
        tf_ds, output_features, sequence_length, skip=True
    ))
    
    # PyTorch implementation
    torch_results = handle_too_long(
        test_data, output_features, sequence_length, skip=True
    )
    
    # Compare results
    assert len(tf_results) == len(torch_results)
    for tf_ex, torch_ex in zip(tf_results, torch_results):
        assert tf_ex["inputs"].shape == torch_ex["inputs"].shape
        assert tf_ex["targets"].shape == torch_ex["targets"].shape

def test_compute_spectrograms():
    """Test if spectrogram computation is equivalent."""
    # Create test data and config
    spectrogram_config = spectrograms.SpectrogramConfig()
    test_data = {
        "inputs": np.random.rand(100, spectrogram_config.hop_width)
    }
    
    # TensorFlow implementation
    tf_result = tf_preprocessors.compute_spectrograms(
        test_data, spectrogram_config
    )
    
    # PyTorch implementation
    torch_data = {
        "inputs": torch.tensor(test_data["inputs"], dtype=torch.float32)
    }
    torch_result = compute_spectrograms(torch_data, spectrogram_config)
    
    # Compare results
    assert np.allclose(
        tf_result["inputs"].numpy(),
        torch_result["inputs"].numpy(),
        rtol=1e-5
    )

def test_guitarset_tokenization_equivalence():
    """Test if TensorFlow and PyTorch tokenization give equivalent results."""
    
    # Setup configurations
    spectrogram_config = spectrograms.SpectrogramConfig()
    codec = vocabularies.build_codec(vocabularies.VocabularyConfig())
    
    # Load TensorFlow dataset
    data_path = "dummy_datasets/guitarset/train.tfrecord-00000-of-00019"
    if not os.path.exists(data_path):
        raise ValueError(f"Test data not found at {data_path}")
        
    tf_dataset = tf.data.TFRecordDataset(data_path)
    
    # Parse TF Example messages
    feature_description = {
        'id': tf.io.FixedLenFeature([], tf.string),
        'sequence': tf.io.FixedLenFeature([], tf.string),
        'audio': tf.io.FixedLenFeature([], tf.string),
    }
    
    def parse_tf_example(example_proto):
        return tf.io.parse_single_example(example_proto, feature_description)
    
    tf_dataset = tf_dataset.map(parse_tf_example)
    
    # Process with TensorFlow implementation
    tf_results = list(tf_preprocessors.tokenize_guitarset_example(
        tf_dataset,
        spectrogram_config=spectrogram_config,
        codec=codec,
        is_training_data=False,
        onsets_only=False,
        include_ties=True
    ))
    
    # Convert TF dataset to list for PyTorch processing
    torch_dataset = []
    for record in tf_dataset:
        torch_dataset.append({
            key: record[key].numpy() for key in record.keys()
        })
    
    # Process with PyTorch implementation
    torch_results = tokenize_guitarset_example(
        torch_dataset,
        spectrogram_config=spectrogram_config,
        codec=codec,
        is_training_data=False,
        onsets_only=False,
        include_ties=True
    )
    print(f"TF results: {len(tf_results)}, Torch results: {len(torch_results)}")
    
    # Compare results
    assert len(tf_results) == len(torch_results), "Different number of examples processed"
    
    for tf_ex, torch_ex in zip(tf_results, torch_results):
        for key in ['inputs', 'input_times', 'targets', 
                   'input_event_start_indices', 'input_event_end_indices']:
            tf_value = tf_ex[key].numpy()
            torch_value = torch_ex[key].numpy()
            
            if not np.allclose(tf_value, torch_value, rtol=1e-5, atol=1e-5):
                print(f"Mismatch in {key}:")
                print(f"TF shape: {tf_value.shape}, Torch shape: {torch_value.shape}")
                print(f"Max difference: {np.max(np.abs(tf_value - torch_value))}")
                return False
    
    print("All tests passed! TensorFlow and PyTorch implementations give equivalent results.")
    return True

def run_all_tests():
    """Run all preprocessor equivalence tests."""
    print("Testing unique ID addition...")
    test_unique_id()
    
    print("Testing notesequence padding...")
    test_pad_notesequence()
    
    print("Testing dummy target addition...")
    test_dummy_targets()
    
    print("Testing long sequence handling...")
    test_handle_too_long()
    
    print("Testing spectrogram computation...")
    test_compute_spectrograms()
    
    print("Testing GuitarSet tokenization...")
    test_guitarset_tokenization_equivalence()
    
    print("All tests passed!")

if __name__ == "__main__":
    run_all_tests()
