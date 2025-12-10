import json
import pickle
from typing import Any, Mapping
import librosa
import note_seq
import numpy as np
from torch.utils.data import Dataset
import torch
import torchaudio

from torch_model import vocabularies, note_sequences, run_length_encoding
from torch_model.encodec_processor import EncodecProcessor


### Preprocessing functions ###
def tokenize(
    example,
    sample_rate_out=32000,  # encodec input
    is_training_data=False,
    codec=None,
):
    # Add all the notes from the tracks to a single NoteSequence.
    ns = example["sequence"]
    audio_samples = example["audio"]
    example_id = example["id"]
    sample_rate_in = example["sample_rate"]

    if is_training_data:
        # Trim overlapping notes in training (as our event vocabulary cannot
        # represent them), but preserve original NoteSequence for eval.
        ns = note_sequences.trim_overlapping_notes(ns)

    if sample_rate_in != sample_rate_out:
        audio_samples = librosa.resample(audio_samples, sample_rate_in, sample_rate_out)

    if example_id is not None:
        ns.id = example_id
    times, values = note_sequences.note_sequence_to_onsets_and_offsets_and_programs(ns)

    audio_end_time = audio_samples.shape[-1] / sample_rate_out
    # I set a granularity of 0.1 seconds, a bit arbitrary (irene)
    frame_times = np.arange(0, audio_end_time, step=0.1, dtype=np.float32)

    (
        events,
        event_start_indices,
        event_end_indices,
        state_events,
        state_event_indices,
    ) = run_length_encoding.encode_and_index_events(
        state=note_sequences.NoteEncodingState(),
        event_times=times,
        event_values=values,
        encode_event_fn=note_sequences.note_event_data_to_events,
        codec=codec,
        frame_times=frame_times,
        encoding_state_to_events_fn=(note_sequences.note_encoding_state_to_events),
    )

    return {
        "inputs": audio_samples,
        "targets": events,
        "input_event_start_indices": event_start_indices,  # mapping from event to segment beginning
        "input_event_end_indices": event_end_indices,  # mapping from event to segment end
        "state_events": state_events,
        "input_state_event_indices": state_event_indices,
        "sequence": ns.SerializeToString(),
    }


def select_random_segment(example, sample_rate, state_events_end_token=None):
    """Select a random chunk of audio and corresponding sequence."""
    frame_samples = int(0.1 * sample_rate)
    segment_samples = 2 * sample_rate
    segment_frames = int(segment_samples / frame_samples)
    frames_starts_in_samples = np.arange(
        0, example["inputs"].shape[-1], step=frame_samples, dtype=np.int32
    )
    # frame_start_idx = np.random.randint(
    #     len(frames_starts_in_samples) - segment_frames - 1
    # )
    frame_start_idx = 9
    frame_start_sample = frames_starts_in_samples[frame_start_idx]
    frame_end_idx = frame_start_idx + segment_frames
    frame_end_sample = frames_starts_in_samples[frame_end_idx]
    example["inputs"] = example["inputs"][frame_start_sample:frame_end_sample]

    event_start_idx = example["input_event_start_indices"][frame_start_idx]
    event_end_idx = example["input_event_end_indices"][frame_end_idx - 1]
    example["targets"] = example["targets"][event_start_idx:event_end_idx]

    if state_events_end_token is not None:
        # Extract the state events corresponding to the audio start token, and
        # prepend them to the targets array.
        state_event_start_idx = example["input_state_event_indices"][frame_start_idx]
        state_event_end_idx = state_event_start_idx + 1
        while (
            example["state_events"][state_event_end_idx - 1] != state_events_end_token
        ):
            state_event_end_idx += 1
        example["targets"] = np.concatenate(
            [
                example["state_events"][state_event_start_idx:state_event_end_idx],
                example["targets"],
            ],
            axis=0,
        )

    return example


def map_midi_programs(example, codec=None, granularity_type="full"):
    granularity = vocabularies.PROGRAM_GRANULARITIES[granularity_type]
    example["targets"] = granularity.tokens_map_fn(example["targets"], codec)
    return example


def run_length_encode_shifts(example, codec):
    """Combine leading/interior shifts, trim trailing shifts.

    Args:
      features: Dict of features to process.

    Returns:
      A dict of features.
    """
    events = example["targets"]

    shift_steps = 0
    total_shift_steps = 0
    output = torch.tensor([], dtype=torch.int32)

    for event in events:
        if codec.is_shift_event_index(event):
            shift_steps += 1
            total_shift_steps += 1
        else:
            if shift_steps > 0:
                shift_steps = total_shift_steps
                while shift_steps > 0:
                    output_steps = min(codec.max_shift_steps, shift_steps)
                    output = torch.cat(
                        [output, torch.tensor([output_steps], dtype=torch.int32)]
                    )
                    shift_steps -= output_steps
            output = torch.cat([output, torch.tensor([event], dtype=torch.int32)])

    example["targets"] = output
    return example


def remove_redundant_state_changes(
    example, codec, state_change_event_types=["velocity", "program"]
) -> Mapping[str, Any]:
    """Remove redundant tokens e.g. duplicate velocity changes from sequence."""
    state_change_event_ranges = [
        codec.event_type_range(event_type) for event_type in state_change_event_types
    ]
    current_state = torch.zeros(len(state_change_event_ranges), dtype=torch.int32)
    output = torch.tensor([], dtype=torch.int32)

    for event in example["targets"]:
        is_redundant = False
        for i, (min_index, max_index) in enumerate(state_change_event_ranges):
            if (min_index <= event) and (event <= max_index):
                if current_state[i] == event:
                    is_redundant = True
                current_state[i] = event
        if not is_redundant:
            output = torch.cat([output, torch.tensor([event], dtype=torch.int32)])

    example["targets"] = output
    return example


def vocab_encode_and_add_eos_token(example, vocab):
    targets = vocab.encode(example["targets"].tolist())
    targets = torch.tensor(targets, dtype=torch.long)
    eos_token = torch.tensor([vocab.eos_id], dtype=torch.long)
    example["targets"] = torch.cat([targets, eos_token], dim=0)
    return example


def encode_input(example, encoder, mode="concat"):
    example["inputs"], _, _ = encoder.encode(example["inputs"].squeeze(0), encoder.out_sample_rate)
    example["inputs"] = example["inputs"].squeeze(0).squeeze(0)
    return example


class GeneralAudioDataset(Dataset):
    def __init__(
        self,
        path,
        codec,
        split="train",
        audio_encoder=EncodecProcessor,
        sample_rate=32000,
        **kwargs,
    ):
        super().__init__()

        if split == "train":
            self.dataset_path = path / "train"
        elif split == "validation":
            self.dataset_path = path / "eval"
        elif split == "test":
            self.dataset_path = path / "test"
        else:
            raise NotImplementedError(
                f"Split {split} not implemented, options are 'train', 'validation', 'test'"
            )
        self.split = split
        self.sample_rate = sample_rate
        self.codec = codec
        self.vocab = vocabularies.vocabulary_from_codec(codec)
        self.audio_encoder = audio_encoder
        # put all the folders in dataset_path in a list
        folders_list = list(self.dataset_path.glob("*"))
        self.folders_list = [
            folder for folder in folders_list if "Track" in str(folder)
        ]
        self.length = len(self.folders_list)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int):
        filename = self.folders_list[index]
        audio_path = filename / "audio.wav"
        sequence_path = filename / "sequence.mid"
        audio, sample_rate = torchaudio.load(audio_path)
        ns = note_seq.midi_file_to_note_sequence(sequence_path)
        with open(filename / "metadata.json", "r") as f:
            metadata = json.load(f)
        assert metadata["sample_rate"] == sample_rate
        example = {
            "audio": audio[0],
            "sequence": ns,
            "id": metadata["id"],
            "sample_rate": sample_rate,
        }
        example = self.preprocess_example(example)
        return example

    def preprocess_example(self, example):
        is_training_data = self.split == "train"
        example = tokenize(
            example,
            sample_rate_out=32000,
            is_training_data=is_training_data,
            codec=self.codec,
        )
        # TODO: avoid hardcoding the tie token
        example = select_random_segment(
            example, self.sample_rate, state_events_end_token=1131
        )
        example = map_midi_programs(example, codec=self.codec, granularity_type="full")
        example = run_length_encode_shifts(example, self.codec)
        example = remove_redundant_state_changes(example, self.codec)
        example = vocab_encode_and_add_eos_token(example, self.vocab)
        example = encode_input(example, self.audio_encoder)
        return example

    def __repr__(self) -> str:
        return f"GeneralAudioDataset(n_instances={len(self)}, file_path={self.dataset_path})"


if __name__ == "__main__":
    pass
