import numpy as np
import torch
import note_seq
from typing import Callable, Optional, Sequence, Tuple

from utils import note_sequences, run_length_encoding, spectrograms
from utils.utils import TaskFeature


def guitarset_instrument_to_program(instrument: str) -> int:
    """GuitarSet is all guitar, return the first MIDI guitar program."""
    if instrument == "Clean Guitar":
        return 24
    else:
        raise ValueError("Unknown GuitarSet instrument: %s" % instrument)


def tokenize_guitarset_example(
    dataset: list,  # List of dictionaries representing the dataset
    spectrogram_config,
    codec,
    is_training_data: bool,
    onsets_only: bool,
    include_ties: bool,
) -> list:
    """Tokenize a GuitarSet transcription example.

    PyTorch version of the tokenizer that works with Python lists/dicts instead of tf.data.Dataset
    """

    def _preprocess_example(ex, name):
        assert "inst_names" not in ex, "Key `inst_names` is already populated."
        ex["inst_names"] = [name]
        ex["instrument_sequences"] = [ex.pop("sequence")]
        return ex

    # Process each example in the dataset
    processed_dataset = []
    for example in dataset:
        # Preprocess example
        example = _preprocess_example(example, "Clean Guitar")

        # Tokenize with program lookup
        tokenized = tokenize_example_with_program_lookup(
            [example],  # Pass as single-element list
            spectrogram_config=spectrogram_config,
            codec=codec,
            is_training_data=is_training_data,
            inst_name_to_program_fn=guitarset_instrument_to_program,
            onsets_only=onsets_only,
            include_ties=include_ties,
            id_feature_key="id",
        )
        processed_dataset.extend(tokenized)

    return processed_dataset


# Note: You'll also need to implement tokenize_example_with_program_lookup() for PyTorch
# as it is called by this function. The implementation would be similar but using
# PyTorch tensors instead of TensorFlow operations.


def tokenize_example_with_program_lookup(
    dataset: list,  # List of dictionaries representing dataset examples
    spectrogram_config,
    codec,
    is_training_data: bool,
    onsets_only: bool,
    include_ties: bool,
    inst_name_to_program_fn: Callable[[str], int],
    id_feature_key: Optional[str] = None,
) -> list:
    """PyTorch version of tokenize_example_with_program_lookup.

    Works with Python lists/dicts instead of tf.data.Dataset and returns PyTorch tensors.
    """
    del is_training_data  # Unused

    def tokenize(sequences, inst_names, audio, example_id=None):
        # Add all the notes from the tracks to a single NoteSequence
        ns = note_seq.NoteSequence(ticks_per_quarter=220)
        tracks = [note_seq.NoteSequence.FromString(seq) for seq in sequences]

        assert len(tracks) == len(inst_names)
        for track, inst_name in zip(tracks, inst_names):
            program = inst_name_to_program_fn(inst_name)
            add_track_to_notesequence(
                ns, track, program=program, is_drum=False, ignore_pitch_bends=False
            )

        note_sequences.assign_instruments(ns)
        note_sequences.validate_note_sequence(ns)

        if example_id is not None:
            ns.id = example_id

        # Convert audio to samples
        samples = note_seq.audio_io.wav_data_to_samples_librosa(
            audio, sample_rate=spectrogram_config.sample_rate
        )

        frames, frame_times = _audio_to_frames(samples, spectrogram_config)

        if onsets_only:
            times, values = note_sequences.note_sequence_to_onsets(ns)
        else:
            times, values = (
                note_sequences.note_sequence_to_onsets_and_offsets_and_programs(ns)
            )

        # Clear unnecessary control changes
        del ns.control_changes[:]

        # Encode events
        (
            events,
            event_start_indices,
            event_end_indices,
            state_events,
            state_event_indices,
        ) = run_length_encoding.encode_and_index_events(
            state=note_sequences.NoteEncodingState() if include_ties else None,
            event_times=times,
            event_values=values,
            encode_event_fn=note_sequences.note_event_data_to_events,
            codec=codec,
            frame_times=frame_times,
            encoding_state_to_events_fn=(
                note_sequences.note_encoding_state_to_events if include_ties else None
            ),
        )

        # Initialize event arrays with defaults matching TF behavior
        if len(events) == 0:
            events = torch.tensor([1], dtype=torch.int32)  # Use 1 instead of empty
        if len(event_start_indices) == 0:
            event_start_indices = torch.zeros(len(frame_times), dtype=torch.int32)
        if len(event_end_indices) == 0:
            event_end_indices = torch.zeros(len(frame_times), dtype=torch.int32)
        if len(state_events) == 0:
            state_events = torch.zeros(1, dtype=torch.int32)  # Single zero element
        if len(state_event_indices) == 0:
            state_event_indices = torch.zeros(len(frame_times), dtype=torch.int32)

        # Convert numpy arrays to PyTorch tensors
        return {
            "inputs": torch.tensor(frames, dtype=torch.float32),
            "input_times": torch.tensor(frame_times, dtype=torch.float32),
            "targets": torch.tensor(events, dtype=torch.int32),
            "input_event_start_indices": torch.tensor(
                event_start_indices, dtype=torch.int32
            ),
            "input_event_end_indices": torch.tensor(
                event_end_indices, dtype=torch.int32
            ),
            "state_events": torch.tensor(state_events, dtype=torch.int32),
            "input_state_event_indices": torch.tensor(
                state_event_indices, dtype=torch.int32
            ),
            "sequence": ns.SerializeToString(),
        }

    processed_dataset = []
    for record in dataset:
        args = [
            record["instrument_sequences"],
            record["inst_names"],
            record["audio"],
        ]
        if id_feature_key is not None:
            args.append(record[id_feature_key])

        # Process single record
        result = tokenize(*args)

        # Include other inputs from record
        for key in record:
            if key not in result and key not in ["audio"]:
                result[key] = record[key]

        processed_dataset.append(result)

    return processed_dataset


def _audio_to_frames(
    samples: Sequence[float], spectrogram_config
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert audio samples to non-overlapping frames and frame times."""
    frame_size = spectrogram_config.hop_width

    # Convert to tensor if not already
    if not isinstance(samples, torch.Tensor):
        samples = torch.tensor(samples, dtype=torch.float32)

    # Calculate number of frames needed to match TF exactly
    num_frames = (len(samples) + frame_size - 1) // frame_size
    target_length = num_frames * frame_size

    # Pad samples to match TF behavior exactly
    pad_length = target_length - len(samples)
    samples = torch.nn.functional.pad(samples, (0, pad_length))

    # Reshape into frames
    frames = samples.view(num_frames, frame_size)

    # Calculate frame times to match TF
    times = (
        torch.arange(num_frames, dtype=torch.float32)
        / spectrogram_config.frames_per_second
    )

    return frames, times


class PitchBendError(Exception):
    pass


def add_track_to_notesequence(
    ns: note_seq.NoteSequence,
    track: note_seq.NoteSequence,
    program: int,
    is_drum: bool,
    ignore_pitch_bends: bool,
):
    """Add a track to a NoteSequence.

    PyTorch version that maintains the same functionality but with better error handling.
    """
    if track.pitch_bends and not ignore_pitch_bends:
        raise PitchBendError()

    # Apply sustain control changes
    track_sus = note_seq.apply_sustain_control_changes(track)

    # Add notes to sequence
    for note in track_sus.notes:
        note.program = program
        note.is_drum = is_drum
        ns.notes.extend([note])
        ns.total_time = max(ns.total_time, note.end_time)


def add_unique_id(dataset: list) -> list:
    """Add unique integer ID to each example in a dataset.

    Args:
        dataset: List of dictionaries representing examples
    Returns:
        List of dictionaries with added unique_id field
    """
    for i, example in enumerate(dataset):
        example["unique_id"] = [i]
    return dataset


def pad_notesequence_array(example: dict) -> dict:
    """Pad the NoteSequence array so it can later be split.

    Args:
        example: Dictionary containing example data
    Returns:
        Dictionary with padded sequence field
    """
    if "sequence" not in example or "input_times" not in example:
        return example

    # For bytes data (serialized NoteSequence), return as list of bytes
    sequence = example["sequence"]
    pad_size = len(example["input_times"]) - 1

    if isinstance(sequence, (str, bytes)):
        example["sequence"] = [sequence] + [b""] * pad_size
        return example

    # For tensor data, use original padding logic
    if not isinstance(sequence, torch.Tensor):
        sequence = torch.tensor([sequence])

    example["sequence"] = torch.nn.functional.pad(sequence.unsqueeze(0), (0, pad_size))

    # Ensure all required tensors exist and are properly padded
    required_keys = [
        "input_event_start_indices",
        "input_event_end_indices",
        "state_events",
        "input_state_event_indices",
    ]

    pad_size = len(example["input_times"]) - 1

    for key in required_keys:
        if key not in example:
            # Initialize missing tensors with zeros
            example[key] = torch.zeros(len(example["input_times"]), dtype=torch.int32)
        elif not isinstance(example[key], torch.Tensor):
            example[key] = torch.tensor(example[key], dtype=torch.int32)

        # Pad if needed
        if key != "state_events":  # state_events don't get padded
            current_size = len(example[key])
            if current_size < len(example["input_times"]):
                example[key] = torch.nn.functional.pad(
                    example[key],
                    (0, len(example["input_times"]) - current_size),
                    mode="constant",
                    value=0,
                )

    return example


def add_dummy_targets(example: dict) -> dict:
    """Add dummy targets; used in eval when targets are not actually used.

    Args:
        example: Dictionary containing example data
    Returns:
        Dictionary with added empty targets field
    """
    example["targets"] = torch.tensor([], dtype=torch.int32)
    return example


def handle_too_long(
    example: dict, output_features: dict, sequence_length: dict, skip: bool = False
) -> Optional[dict]:
    """Handle sequences that are too long by either failing or skipping them.

    Args:
        example: Dictionary containing example data
        output_features: Dictionary of feature specifications
        sequence_length: Dictionary of maximum lengths for each feature
        skip: If True, return None for examples that are too long

    Returns:
        Modified example dict, or None if skipping and example is too long
    """

    def max_length_for_key(key):
        max_length = sequence_length[key]
        if hasattr(output_features[key], "add_eos") and output_features[key].add_eos:
            max_length -= 1
        return max_length

    def get_length(value):
        """Get length of a value, handling both tensors and lists."""
        if isinstance(value, (torch.Tensor, np.ndarray)):
            return value.shape[0] if value.shape else 0
        return len(value) if value is not None else 0

    if skip:
        # Check if any feature is too long
        for key, value in example.items():
            if key in output_features:
                seq_len = get_length(value)
                if seq_len > max_length_for_key(key):
                    return None

    # Assert no features exceed max length
    for key, value in example.items():
        if key in output_features:
            seq_len = get_length(value)
            max_length = max_length_for_key(key)
            assert (
                seq_len <= max_length
            ), f'Value for "{key}" field exceeds maximum length ({seq_len} > {max_length})'

    return example


def split_tokens_to_inputs_length(
    example: dict,
    sequence_length: dict,
    output_features: dict,
    feature_key: str = "inputs",
    additional_feature_keys: list = None,
    passthrough_feature_keys: list = None,
) -> list:
    """Split features based on sequence length config."""
    # Adjust max_length for add_eos
    max_length = sequence_length[feature_key]
    needs_eos = (
        isinstance(output_features[feature_key], TaskFeature)
        and output_features[feature_key].add_eos
    )
    if needs_eos:
        max_length -= 1

    input_length = len(example[feature_key])

    # Single example case - return as is if within length
    if input_length <= max_length:
        return [example]

    # Calculate number of splits needed
    num_splits = (input_length + max_length - 1) // max_length

    # Create splits
    splits = []
    for i in range(num_splits):
        start_idx = i * max_length
        end_idx = min((i + 1) * max_length, input_length)

        # Trim end_idx by 1 if this split is max_length and needs EOS token
        if needs_eos and (end_idx - start_idx) == max_length + 1:
            end_idx -= 1

        new_example = {}

        # Split main feature
        new_example[feature_key] = example[feature_key][start_idx:end_idx]

        # Split additional features and their associated indices
        if additional_feature_keys:
            for key in additional_feature_keys:
                if key in example:
                    new_example[key] = example[key][start_idx:end_idx]

        # Always include these event indices when splitting
        index_keys = [
            "input_event_start_indices",
            "input_event_end_indices",
            "state_events",
            "input_state_event_indices",
        ]
        for key in index_keys:
            if key in example:
                if key == "state_events":
                    # state_events don't get split, pass through whole array
                    new_example[key] = example[key]
                else:
                    # Other indices need to be split
                    new_example[key] = example[key][start_idx:end_idx]

        # Pass through specified features
        if passthrough_feature_keys:
            for key in passthrough_feature_keys:
                if key in example:
                    new_example[key] = example[key]

        splits.append(new_example)

    return splits


def tokenize_and_append_eos(
    example: dict,
    output_features: dict,
    copy_pretokenized: bool = False,
    sequence_length: Optional[dict] = None,
) -> dict:
    """Tokenizes and appends EOS token to features in an example.

    PyTorch version of seqio's tokenize_and_append_eos preprocessor.

    Args:
        example: Dictionary containing feature data
        output_features: Dictionary of features to expected output types
        copy_pretokenized: Whether to copy pretokenized fields
        sequence_length: Optional dictionary of feature length limits

    Returns:
        Dictionary with tokenized features and appended EOS tokens where specified
    """
    # Handle each feature specified in output_features
    for feature_name, feature_spec in output_features.items():
        if feature_name not in example:
            continue

        # Skip features that don't need tokenization
        if not hasattr(feature_spec, "vocabulary"):
            continue

        # Get the vocabulary for this feature
        vocab = feature_spec.vocabulary

        # Convert raw inputs to tokenized format if needed
        if hasattr(vocab, "encode"):
            if copy_pretokenized:
                example[f"{feature_name}_pretokenized"] = example[feature_name]
            # Encode the values using the vocabulary
            values = example[feature_name]
            # Check for empty lists/tensors
            if (
                isinstance(values, (list, np.ndarray, torch.Tensor))
                and len(values) == 0
            ):
                # Return tensor with single zeros dimension to match TF behavior
                example[feature_name] = torch.tensor([0], dtype=torch.int32)
                continue
            if not isinstance(values, (list, np.ndarray)):
                values = [values]
            example[feature_name] = vocab.encode(values)

        # Convert to torch tensor if not already
        # HACK: if it is a list of one element pick the first element
        if isinstance(example[feature_name], list):
            if len(example[feature_name]) == 0:
                example[feature_name] = torch.tensor([], dtype=torch.int32)
                continue
            if len(example[feature_name]) == 1:
                example[feature_name] = example[feature_name][0]

        if not isinstance(example[feature_name], torch.Tensor):
            example[feature_name] = torch.tensor(example[feature_name])

        # Check for empty tensor before appending EOS
        if example[feature_name].numel() == 0:
            continue

        # Append EOS token if specified in feature config
        if hasattr(feature_spec, "add_eos") and feature_spec.add_eos:
            if hasattr(vocab, "eos_id"):
                eos_id = vocab.eos_id
            else:
                # Default to -1 if no explicit EOS token defined
                eos_id = -1

            # Append EOS token
            example[feature_name] = torch.cat(
                [
                    example[feature_name],
                    torch.tensor([eos_id], dtype=example[feature_name].dtype),
                ]
            )

        # Verify sequence length if provided
        if sequence_length is not None and feature_name in sequence_length:
            if len(example[feature_name]) > sequence_length[feature_name]:
                raise ValueError(
                    f"Feature {feature_name} exceeds maximum length: "
                    f"{len(example[feature_name])} > {sequence_length[feature_name]}"
                )

    return example


def flatten_frames(frames):
    """Convert frames back into a flat array of samples. PyTorch version."""
    if isinstance(frames, torch.Tensor):
        return frames.reshape(-1)
    # Handle numpy arrays
    frames = torch.tensor(frames)
    return frames.reshape(-1)


def compute_spectrograms(example: dict, spectrogram_config) -> dict:
    """Compute spectrograms from input frames.

    PyTorch version that matches TensorFlow implementation in preprocessors.py.

    Args:
        example: Dictionary with 'inputs' field containing audio frames
        spectrogram_config: Configuration for spectrogram computation
    Returns:
        Dictionary with spectrograms in 'inputs' field and raw samples in 'raw_inputs'
    """
    # Keep raw samples
    samples = spectrograms.flatten_frames(example["inputs"])
    example["inputs"] = spectrograms.compute_spectrogram(samples, spectrogram_config)
    example["raw_inputs"] = samples
    return example
