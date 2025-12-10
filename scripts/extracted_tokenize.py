from typing import Any, Callable, Mapping, Optional, Sequence, Tuple, TypeVar

from absl import logging
import gin
from immutabledict import immutabledict
import librosa

from jax_legacy_model.jax_utils import event_codec
from jax_legacy_model.jax_utils import note_sequences
from jax_legacy_model.jax_utils import run_length_encoding
from jax_legacy_model.jax_utils import spectrograms
from jax_legacy_model.jax_utils import vocabularies

import note_seq
import numpy as np
import tensorflow as tf

from jax_legacy_model.jax_utils import tasks
from torch_model.encodec_processor import PitchBendError
from utils.utils import load_test_dataset


def add_track_to_notesequence(
    ns: note_seq.NoteSequence,
    track: note_seq.NoteSequence,
    program: int,
    is_drum: bool,
    ignore_pitch_bends: bool,
):
    """Add a track to a NoteSequence."""
    if track.pitch_bends and not ignore_pitch_bends:
        print("Pitch bends are not supported in this function.")
    track_sus = note_seq.apply_sustain_control_changes(track)
    for note in track_sus.notes:
        note.program = program
        note.is_drum = is_drum
        ns.notes.extend([note])
        ns.total_time = max(ns.total_time, note.end_time)
    
_SLAKH_CLASS_PROGRAMS = immutabledict({
    'Acoustic Piano': 0,
    'Electric Piano': 4,
    'Chromatic Percussion': 8,
    'Organ': 16,
    'Acoustic Guitar': 24,
    'Clean Electric Guitar': 26,
    'Distorted Electric Guitar': 29,
    'Acoustic Bass': 32,
    'Electric Bass': 33,
    'Violin': 40,
    'Viola': 41,
    'Cello': 42,
    'Contrabass': 43,
    'Orchestral Harp': 46,
    'Timpani': 47,
    'String Ensemble': 48,
    'Synth Strings': 50,
    'Choir and Voice': 52,
    'Orchestral Hit': 55,
    'Trumpet': 56,
    'Trombone': 57,
    'Tuba': 58,
    'French Horn': 60,
    'Brass Section': 61,
    'Soprano/Alto Sax': 64,
    'Tenor Sax': 66,
    'Baritone Sax': 67,
    'Oboe': 68,
    'English Horn': 69,
    'Bassoon': 70,
    'Clarinet': 71,
    'Pipe': 73,
    'Synth Lead': 80,
    'Synth Pad': 88
})

_GUITARSET_CLASS_PROGRAMS = immutabledict({
    'Clean Guitar': 24,
})

def general_instr_to_program(inst_name: str, dataset: str) -> int:
    """Map Slakh class string to program number and boolean indicating drums."""
    if dataset == 'slakh':
        if inst_name == 'Drums':
            return 0, True
        elif inst_name not in _SLAKH_CLASS_PROGRAMS:
            raise ValueError('unknown Slakh class: %s' % inst_name)
        else:
            return _SLAKH_CLASS_PROGRAMS[inst_name], False
    elif dataset == 'guitarset':
        return _GUITARSET_CLASS_PROGRAMS[inst_name], False

def tokenize(
    sequences,
    inst_names,
    audio,
    example_id=None,
    spectrogram_config=None,
    onsets_only=False,
    is_training_data=False,
    include_ties=False,
    codec=None,
    dataset="guitarset",
):
    # Add all the notes from the tracks to a single NoteSequence.
    ns = note_seq.NoteSequence(ticks_per_quarter=220)
    tracks = [note_seq.NoteSequence.FromString(seq) for seq in sequences]
    assert len(tracks) == len(inst_names)
    for track, inst_name in zip(tracks, inst_names):
        program, is_drum = general_instr_to_program(inst_name, dataset)

        # Note that there are no pitch bends in URMP data; the below block will
        # raise PitchBendError if one is encountered.
        try:
            add_track_to_notesequence(
                ns, track, program=program, is_drum=is_drum, ignore_pitch_bends=False
            )
        except PitchBendError:
            # TODO(iansimon): is there a way to count these?
            return

    note_sequences.assign_instruments(ns)
    note_sequences.validate_note_sequence(ns)
    if is_training_data:
        # Trim overlapping notes in training (as our event vocabulary cannot
        # represent them), but preserve original NoteSequence for eval.
        ns = note_sequences.trim_overlapping_notes(ns)

    if example_id is not None:
        ns.id = example_id

    samples = note_seq.audio_io.wav_data_to_samples_librosa(
        audio, sample_rate=spectrogram_config.sample_rate
    )

    logging.info(
        "Got samples for %s::%s with length %d", ns.id, ns.filename, len(samples)
    )

    if onsets_only:
        times, values = note_sequences.note_sequence_to_onsets(ns)
    else:
        times, values = note_sequences.note_sequence_to_onsets_and_offsets_and_programs(
            ns
        )

    # The original NoteSequence can have a lot of control changes we don't need;
    # delete them.
    del ns.control_changes[:]
    
    # each frame every 2 seconds until the end of the audio
    # this is the frame rate of the spectrogram
    # frames, frame_times = _audio_to_frames(samples, spectrogram_config)
    audio_end_time = len(samples) / spectrogram_config.sample_rate
    frame_times = np.arange(0, audio_end_time, step=2.,  dtype=np.float32)
    
    (events, event_start_indices, event_end_indices,
        state_events, state_event_indices) = (
            run_length_encoding.encode_and_index_events(
                state=note_sequences.NoteEncodingState() if include_ties else None,
                event_times=times,
                event_values=values,
                encode_event_fn=note_sequences.note_event_data_to_events,
                codec=codec,
                frame_times=frame_times,
                encoding_state_to_events_fn=(
                    note_sequences.note_encoding_state_to_events
                    if include_ties else None)))

    return {
        "inputs": samples,
        "targets": events,
        "input_event_start_indices": event_start_indices, # mapping from event to segment beginning
        "input_event_end_indices": event_end_indices, # mapping from event to segment end
        "state_events": state_events,
        "input_state_event_indices": state_event_indices,
        "sequence": ns.SerializeToString(),
    }


# define main
if __name__ == "__main__":
    # read guitarset dataset
    ds = load_test_dataset(
        "/home/ubuntu/latent-midi-transcription-torch/dummy_datasets/guitarset/train_small.tfrecord-00000-of-00019"
    )
    ds = list(ds.as_numpy_iterator())
    sequences = [ds[0]["sequence"]]
    audio = ds[0]["audio"]
    example_id = ds[0]["id"].decode()
    spectrogram_config = spectrograms.SpectrogramConfig()
    codec = vocabularies.build_codec(tasks.VOCAB_CONFIG_NOVELOCITY)

    tokenized_ds = tokenize(
        sequences,
        ["Clean Guitar"],
        audio,
        example_id=example_id,
        spectrogram_config=spectrogram_config,
        onsets_only=False,
        include_ties=True,
        codec=codec,
    )
