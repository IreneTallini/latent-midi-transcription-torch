import functools

import note_seq
import seqio
import t5
from utils import (
    spectrograms,
    vocabularies,
    event_codec,
    run_length_encoding,
    mixing,
    preprocessors,
    metrics,
)


class DatasetConfig:
    pass

def postprocess(tokens, example, is_target, codec):
    """Transcription postprocessing function."""
    tokens = trim_eos(tokens)

    if is_target:
        return {
            "unique_id": example["unique_id"][0],
            "ref_ns": (
                note_seq.NoteSequence.FromString(example["sequence"][0])
                if example["sequence"][0]
                else None
            ),
            "ref_tokens": tokens,
        }

    start_time = example["input_times"][0]
    # Round down to nearest symbolic token step.
    start_time -= start_time % (1 / codec.steps_per_second)

    return {
        "unique_id": example["unique_id"][0],
        "raw_inputs": example["raw_inputs"],
        "est_tokens": tokens,
        "start_time": start_time,
    }


def evaluate(
    dataset_config: DatasetConfig,
    spectrogram_config: spectrograms.SpectrogramConfig,
    vocab_config: vocabularies.VocabularyConfig,
    tokenize_fn,  # TODO(iansimon): add type signature
    onsets_only: bool,
    include_ties: bool,
    skip_too_long: bool = False,
) -> None:
    """Add note transcription task to seqio.TaskRegistry."""
    codec = vocabularies.build_codec(vocab_config)
    
    track_specs = dataset_config.track_specs if dataset_config.track_specs else None

    # Preprocess eval data

    preprocessors=[
        functools.partial(
            tokenize_fn,
            spectrogram_config=spectrogram_config,
            codec=codec,
            is_training_data=False,
            onsets_only=onsets_only,
            include_ties=include_ties,
        ),
        preprocessors.add_unique_id,
        preprocessors.pad_notesequence_array,
        functools.partial(
            t5.data.preprocessors.split_tokens_to_inputs_length,
            feature_key="inputs",
            additional_feature_keys=["input_times", "sequence"],
            passthrough_feature_keys=["unique_id"],
        ),
        # Add dummy targets as they are dropped during the above split to
        # avoid memory blowups, but expected to be present by seqio; the
        # evaluation metrics currently only use the target NoteSequence.
        preprocessors.add_dummy_targets,
        functools.partial(
            preprocessors.compute_spectrograms,
            spectrogram_config=spectrogram_config,
        ),
        functools.partial(preprocessors.handle_too_long, skip=False),
        functools.partial(
            seqio.preprocessors.tokenize_and_append_eos, copy_pretokenized=False
        ),
    ],
    postprocess_fn=functools.partial(postprocess, codec=codec)
    
    # apply preprocessors to eval data
    metric_fns=[
        functools.partial(
            metrics.transcription_metrics,
            codec=codec,
            spectrogram_config=spectrogram_config,
            onsets_only=onsets_only,
            use_ties=include_ties,
            track_specs=track_specs,
        )
    ]
    
    
