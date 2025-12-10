# read a tf record from mt3/guitarset_dummy and save only a few first samples
import base64
import json
import os
import pickle
from immutabledict import immutabledict
import note_seq
import numpy as np
import tensorflow as tf
import torch
import torchaudio
from jax_legacy_model.jax_utils import note_sequences
from utils.utils import ensure_is_torch
from pathlib import Path

_SLAKH_CLASS_PROGRAMS = immutabledict(
    {
        "Acoustic Piano": 0,
        "Electric Piano": 4,
        "Chromatic Percussion": 8,
        "Organ": 16,
        "Acoustic Guitar": 24,
        "Clean Electric Guitar": 26,
        "Distorted Electric Guitar": 29,
        "Acoustic Bass": 32,
        "Electric Bass": 33,
        "Violin": 40,
        "Viola": 41,
        "Cello": 42,
        "Contrabass": 43,
        "Orchestral Harp": 46,
        "Timpani": 47,
        "String Ensemble": 48,
        "Synth Strings": 50,
        "Choir and Voice": 52,
        "Orchestral Hit": 55,
        "Trumpet": 56,
        "Trombone": 57,
        "Tuba": 58,
        "French Horn": 60,
        "Brass Section": 61,
        "Soprano/Alto Sax": 64,
        "Tenor Sax": 66,
        "Baritone Sax": 67,
        "Oboe": 68,
        "English Horn": 69,
        "Bassoon": 70,
        "Clarinet": 71,
        "Pipe": 73,
        "Synth Lead": 80,
        "Synth Pad": 88,
    }
)

_GUITARSET_CLASS_PROGRAMS = immutabledict(
    {
        "Clean Guitar": 24,
    }
)


def general_instr_to_program(inst_name: str, dataset: str) -> int:
    """Map Slakh class string to program number and boolean indicating drums."""
    if dataset == "slakh":
        if inst_name == "Drums":
            return 0, True
        elif inst_name not in _SLAKH_CLASS_PROGRAMS:
            raise ValueError("unknown Slakh class: %s" % inst_name)
        else:
            return _SLAKH_CLASS_PROGRAMS[inst_name], False
    elif dataset == "guitarset":
        return _GUITARSET_CLASS_PROGRAMS[inst_name], False


def assign_instruments(ns: note_seq.NoteSequence) -> None:
    """Assign instrument numbers to notes; modifies NoteSequence in place."""
    program_instruments = {}
    for note in ns.notes:
        if note.program not in program_instruments and not note.is_drum:
            num_instruments = len(program_instruments)
            note.instrument = (
                num_instruments if num_instruments < 9 else num_instruments + 1
            )
            program_instruments[note.program] = note.instrument
        elif note.is_drum:
            note.instrument = 9
        else:
            note.instrument = program_instruments[note.program]


def validate_note_sequence(ns: note_seq.NoteSequence) -> None:
    """Raise ValueError if NoteSequence contains invalid notes."""
    for note in ns.notes:
        if note.start_time >= note.end_time:
            raise ValueError(
                "note has start time >= end time: %f >= %f"
                % (note.start_time, note.end_time)
            )
        if note.velocity == 0:
            raise ValueError("note has zero velocity")


def reduce_tfrecord(file_path, output_file_path, num_samples=2):
    file_path = Path(file_path)
    output_file_path = Path(output_file_path)
    dataset = tf.data.TFRecordDataset(file_path.as_posix())
    smaller_dataset = dataset.take(num_samples)
    # save the smaller dataset
    try:
        with tf.io.TFRecordWriter(output_file_path.as_posix()) as writer:
            for record in smaller_dataset:
                writer.write(record.numpy())
    except Exception as e:
        print(f"Error saving tfrecord {type(e).__name__}")


def load_tf_dataset(data_path, feature_description):
    data_path = Path(data_path)
    def parse_tf_example(example_proto):
        return tf.io.parse_single_example(example_proto, feature_description)

    tf_dataset = tf.data.TFRecordDataset(data_path.as_posix()).map(parse_tf_example)
    return tf_dataset


def convert_tf_example_to_np_example(tf_example):
    # Extract features
    for key in tf_example.keys():
        tf_example[key] = tf_example[key].numpy()

    return tf_example


def save_tf_dataset_audio_and_midi(tf_dataset, output_path):
    for i, record in enumerate(tf_dataset):
        # Extract features
        id = record["id"].numpy()
        print(f"{id=}, {i=}")
        sequence = record["sequence"].numpy()
        ns = note_seq.NoteSequence.FromString(sequence)
        note_seq.sequence_proto_to_midi_file(ns, "{i}.mid")
        audio = record["audio"].numpy()
        audio_samples = note_seq.audio_io.wav_data_to_samples_librosa(
            audio, sample_rate=32000
        )
        torchaudio.save(
            f"{i}.wav", ensure_is_torch(audio_samples[None, :], "cpu"), 32000
        )


class PitchBendError(Exception):
    pass


def add_track_to_notesequence(
    ns: note_seq.NoteSequence,
    track: note_seq.NoteSequence,
    program: int,
    is_drum: bool,
    ignore_pitch_bends: bool,
):
    """Add a track to a NoteSequence."""
    if track.pitch_bends and not ignore_pitch_bends:
        raise PitchBendError
    track_sus = note_seq.apply_sustain_control_changes(track)
    for note in track_sus.notes:
        note.program = program
        note.is_drum = is_drum
        ns.notes.extend([note])
        ns.total_time = max(ns.total_time, note.end_time)


def combine_instr_in_ns(tracks, inst_names, dataset, ignore_pitch_bends=False):
    ns = note_seq.NoteSequence(ticks_per_quarter=220)
    for track, inst_name in zip(tracks, inst_names):
        program, is_drum = general_instr_to_program(inst_name.decode(), dataset=dataset)
        try:
            add_track_to_notesequence(
                ns,
                track,
                program=program,
                is_drum=is_drum,
                ignore_pitch_bends=ignore_pitch_bends,
            )
        except PitchBendError:
            # TODO(iansimon): is there a way to count these?
            return

    note_sequences.assign_instruments(ns)
    note_sequences.validate_note_sequence(ns)
    return ns


def convert_from_tfrecord_to_torch(tf_dataset_path, out_path, feature_description):
    tf_dataset_path = Path(tf_dataset_path)
    out_path = Path(out_path)
    tf_dataset = load_tf_dataset(tf_dataset_path, feature_description)
    for i, record in enumerate(tf_dataset):
        record = convert_tf_example_to_np_example(record)
        if "slakh" in tf_dataset_path.as_posix():
            inst_names = record["inst_names"]
            tracks = [note_seq.NoteSequence.FromString(record) for record in record["note_sequences"]]
            record["sequence"] = combine_instr_in_ns(
                tracks=tracks,
                inst_names=inst_names,
                dataset="slakh",
                ignore_pitch_bends=True,
            )
            sample_rate = 44100
            audio_samples = record["mix"]
            track_id = record["track_id"].decode()
        elif "guitarset" in tf_dataset_path.as_posix():
            inst_names = [b"Clean Guitar"]
            ns = note_seq.NoteSequence.FromString(record["sequence"])
            tracks = [ns]
            record["sequence"] = combine_instr_in_ns(
                tracks=tracks,
                inst_names=inst_names,
                dataset="guitarset",
                ignore_pitch_bends=True,
            )
            sample_rate = 32000
            audio_samples = note_seq.audio_io.wav_data_to_samples_librosa(
                record["audio"], sample_rate=sample_rate
            )
            track_id = record["id"].decode()
        else:
            if "sample_rate" in record:
                sample_rate = int(record["sample_rate"])
            else:
                sample_rate = 32000
            if not isinstance(record["audio"], np.ndarray):
                audio_samples = note_seq.audio_io.wav_data_to_samples_librosa(
                    record["audio"], sample_rate=sample_rate
                )
            else:
                audio_samples = record["audio"]
            track_id = record["id"].decode()
            # if sequence is not already a NoteSequence, convert it
            if not isinstance(record["sequence"], note_seq.NoteSequence):
                record["sequence"] = note_seq.NoteSequence.FromString(record["sequence"])
        metadata = {
            "id": track_id,
            "sample_rate": sample_rate,
        }
        folder = out_path / f"Track_{i}"
        folder.mkdir(parents=True, exist_ok=True)
        # save sequence as MIDI
        note_seq.note_sequence_to_midi_file(record["sequence"], str(folder / "sequence.mid"))
        # save audio as wav
        torchaudio.save(
            str(folder / "audio.wav"),
            ensure_is_torch(audio_samples[None, :], "cpu"),
            sample_rate,
        )
        # save metadata
        with open(folder / "metadata.json", "w") as f:
            json.dump(metadata, f)

def main(folder, dataset, feature_description):
    folder = Path(folder)
    for tf_record_path in folder.iterdir():
        print(f"{tf_record_path=}")
        if tf_record_path.is_file() and "train" in tf_record_path.name:
            print(f"Processing {tf_record_path}")
            out_folder = Path(f"torch_datasets/{dataset}/train")
            out_folder.mkdir(parents=True, exist_ok=True)
            convert_from_tfrecord_to_torch(
                tf_record_path, out_folder, feature_description
            )
        elif tf_record_path.is_file() and ("eval" in tf_record_path.name or "validation" in tf_record_path.name):
            print(f"Processing {tf_record_path}")
            out_folder = Path(f"torch_datasets/{dataset}/eval")
            out_folder.mkdir(parents=True, exist_ok=True)
            convert_from_tfrecord_to_torch(
                tf_record_path, out_folder, feature_description
            )
        elif tf_record_path.is_file() and "test" in tf_record_path.name:
            print(f"Processing {tf_record_path}")
            out_folder = Path(f"torch_datasets/{dataset}/test")
            out_folder.mkdir(parents=True, exist_ok=True)
            convert_from_tfrecord_to_torch(
                tf_record_path, out_folder, feature_description
            )

    print("Done")


if __name__ == "__main__":
    root = Path("/home/ubuntu/latent-midi-transcription-torch/dummy_datasets")
    all_datasets = ["urmp"]
    for dataset in all_datasets:
        if dataset == "guitarset":
            feature_description = {
                "id": tf.io.FixedLenFeature([], tf.string),
                "sequence": tf.io.FixedLenFeature([], tf.string),
                'velocity_range': tf.io.FixedLenFeature([], dtype=tf.string),
                "audio": tf.io.FixedLenFeature([], tf.string),
            }
        elif dataset == "slakh":
            feature_description = {
                "audio_sample_rate": tf.io.FixedLenFeature([], dtype=tf.int64),
                "inst_names": tf.io.FixedLenSequenceFeature(
                    [], dtype=tf.string, allow_missing=True
                ),
                "midi_class": tf.io.FixedLenSequenceFeature(
                    [], dtype=tf.int64, allow_missing=True
                ),
                "mix": tf.io.FixedLenSequenceFeature(
                    [], dtype=tf.float32, allow_missing=True
                ),
                "note_sequences": tf.io.FixedLenSequenceFeature(
                    [], dtype=tf.string, allow_missing=True
                ),
                "plugin_name": tf.io.FixedLenSequenceFeature(
                    [], dtype=tf.int64, allow_missing=True
                ),
                "program_num": tf.io.FixedLenSequenceFeature(
                    [], dtype=tf.int64, allow_missing=True
                ),
                "slakh_class": tf.io.FixedLenSequenceFeature(
                    [], dtype=tf.int64, allow_missing=True
                ),
                "src_ids": tf.io.FixedLenSequenceFeature(
                    [], dtype=tf.string, allow_missing=True
                ),
                "stems": tf.io.FixedLenSequenceFeature(
                    [], dtype=tf.float32, allow_missing=True
                ),
                "stems_shape": tf.io.FixedLenFeature([2], dtype=tf.int64),
                "target_type": tf.io.FixedLenFeature([], dtype=tf.string),
                "track_id": tf.io.FixedLenFeature([], dtype=tf.string),
            }
        elif dataset == "maestrov1":
            feature_description = {
                "id": tf.io.FixedLenFeature([], tf.string),
                "sequence": tf.io.FixedLenFeature([], tf.string),
                "audio": tf.io.FixedLenFeature([], tf.string),
            }
        elif dataset == "maestrov3":
            feature_description = {
                "id": tf.io.FixedLenFeature([], tf.string),
                "sequence": tf.io.FixedLenFeature([], tf.string),
                "audio": tf.io.FixedLenFeature([], tf.string),
            }
        elif dataset == "musicnet":
            feature_description = {
                'id': tf.io.FixedLenFeature([], dtype=tf.string),
                'sample_rate': tf.io.FixedLenFeature([], dtype=tf.float32),
                'audio': tf.io.FixedLenSequenceFeature(
                    [], dtype=tf.float32, allow_missing=True),
                'sequence': tf.io.FixedLenFeature([], dtype=tf.string)
            }
        elif dataset == "urmp":
            feature_description = {
                'id': tf.io.FixedLenFeature([], dtype=tf.string),
                'tracks': tf.io.FixedLenSequenceFeature(
                    [], dtype=tf.int64, allow_missing=True),
                'inst_names': tf.io.FixedLenSequenceFeature(
                    [], dtype=tf.string, allow_missing=True),
                'audio': tf.io.FixedLenFeature([], dtype=tf.string),
                'sequence': tf.io.FixedLenFeature([], dtype=tf.string),
                'instrument_sequences': tf.io.FixedLenSequenceFeature(
                    [], dtype=tf.string, allow_missing=True),
            }

        folder = root / dataset
        main(folder, dataset, feature_description)
