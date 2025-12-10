import dataclasses
import os
import json
import shutil
import tempfile
import unittest
from unittest.mock import patch, MagicMock
import numpy as np
import torch
import note_seq
from torch.utils.data import Dataset
from pathlib import Path

from jax_utils import event_codec
from torch_model.torch_dataset import tokenize
from utils.utils import load_test_dataset


# defaults for vocabulary config
DEFAULT_STEPS_PER_SECOND = 100
DEFAULT_MAX_SHIFT_SECONDS = 10
DEFAULT_NUM_VELOCITY_BINS = 127


@dataclasses.dataclass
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


VOCAB_CONFIG_NOVELOCITY = VocabularyConfig(num_velocity_bins=1)


def build_codec(vocab_config: VocabularyConfig):
    """Build event codec."""
    event_ranges = [
        event_codec.EventRange(
            "pitch", note_seq.MIN_MIDI_PITCH, note_seq.MAX_MIDI_PITCH
        ),
        # velocity bin 0 is used for note-off
        event_codec.EventRange("velocity", 0, vocab_config.num_velocity_bins),
        # used to indicate that a pitch is present at the beginning of a segment
        # (only has an "off" event as when using ties all pitch events until the
        # "tie" event belong to the tie section)
        event_codec.EventRange("tie", 0, 0),
        event_codec.EventRange(
            "program", note_seq.MIN_MIDI_PROGRAM, note_seq.MAX_MIDI_PROGRAM
        ),
        event_codec.EventRange(
            "drum", note_seq.MIN_MIDI_PITCH, note_seq.MAX_MIDI_PITCH
        ),
    ]

    return event_codec.Codec(
        max_shift_steps=(
            vocab_config.steps_per_second * vocab_config.max_shift_seconds
        ),
        steps_per_second=vocab_config.steps_per_second,
        event_ranges=event_ranges,
    )


class TestTorchDataset(unittest.TestCase):
    def setUp(self):
        ds = load_test_dataset(
            "/home/ubuntu/latent-midi-transcription-torch/dummy_datasets/guitarset/train_small.tfrecord-00000-of-00019"
        )
        ds = list(ds.as_numpy_iterator())
        self.sequences = [ds[0]["sequence"]]
        self.audio = ds[0]["audio"]
        self.example_id = ds[0]["id"].decode()
        self.instruments = ["Clean Guitar"]
        self.codec = build_codec(VOCAB_CONFIG_NOVELOCITY)
        self.sample_rate = 16000

    def test_tokenize(self):
        tokenized_example = tokenize(
            self.sequences,
            self.instruments,
            self.audio,
            example_id=self.example_id,
            sample_rate=16000,
            onsets_only=False,
            include_ties=True,
            codec=self.codec,
        )
        # test the outputs of tokenize
        # for "inputs" we need only check the sample rate is correct. Since the length of the audio is around 2.

    def test_select_random_segment(self):
        pass

    def test_run_length_encode_shifts(self):
        pass

    def test_remove_redundant_state_changes(self):
        pass

    def test_GeneralAudioDataset_getitem(self):
        pass
