# import the necessary things
from typing import List, Optional, Sequence, Union, Mapping, Any, Tuple
import numpy as np
from note_seq import note_seq
import jax.numpy as jnp
import jax
from jax_legacy_model.jax_utils import spectrograms, vocabularies
from jax_legacy_model.jax_utils.tasks import VOCAB_CONFIG_NOVELOCITY
from jax_legacy_model.jax_utils.metrics import transcription_metrics


spectrogram_config = spectrograms.SpectrogramConfig()
vocab_config = VOCAB_CONFIG_NOVELOCITY
codec = vocabularies.build_codec(vocab_config)
onsets_only = False
include_ties = True


def remove_padding_examples(model_output, indices_2d, mask):
    """Removes padding examples indicated by the mask array.

    Args:
      model_output: model outputs of all the examples (including the padding
        ones). The padding examples are used to make sure during inference, the
        inference function receives full batch if the last batch does not enough
        examples.
      indices_2d: 2d indices of all the examples.
      mask: an array of booleans. 1 indicates valid example, 0 indicates padded
        example that needs to be removed.

    Returns:
      2d-indices and model outputs of all the non-padding examples.
    """
    indices_2d = indices_2d[mask == 1]
    model_output = jax.tree.map(lambda x: x[mask == 1], model_output)

    return indices_2d, model_output


def globally_sort_model_output(model_output, indices_2d):
    """Globally sorts model ouputs by the 2d indices of the examples.

    The sorting is done first by shard id (first index of the 2d-index) and then
    by example id (second index of the 2d-index).

    Args:
      model_output: model outputs of all the examples.
      indices_2d: 2d indices of all the examples.

    Returns:
      sorted model outputs.
    """
    permutation = np.lexsort((indices_2d[:, 1], indices_2d[:, 0]))

    def _sort_by_permutation(x):
        return np.array([x[permutation[i]] for i in range(len(permutation))])

    model_output = jax.tree.map(_sort_by_permutation, model_output)

    return model_output


def from_model_output(  # pylint:disable=missing-function-docstring
    model_output: Union[np.ndarray, Tuple[np.ndarray, np.ndarray]],
    mask: Optional[np.ndarray] = None,
    indices_2d: Optional[np.ndarray] = None,
):
    # for guitarset should be called with mask and indices_2d = None
    num_examples = (
        len(model_output[0]) if isinstance(model_output, tuple) else len(model_output)
    )

    if mask is None:
        mask = jnp.ones((num_examples,), jnp.int32)

    if indices_2d is None:
        indices_2d = jnp.transpose(
            jnp.stack(
                [
                    jnp.zeros((num_examples,), jnp.int32),
                    jnp.arange(num_examples, dtype=jnp.int32),
                ]
            )
        )
    values = {
        "model_output": model_output,
        "indices_2d": indices_2d,
        "mask": mask,
    }
    return values


def trim_eos(tokens: Sequence[int]) -> np.ndarray:
    """If EOS is present, remove it and everything after."""
    tokens = np.array(tokens, np.int32)
    if vocabularies.DECODED_EOS_ID in tokens:
        tokens = tokens[: np.argmax(tokens == vocabularies.DECODED_EOS_ID)]
    return tokens


def postprocess(tokens, example, is_target, codec):
    """Transcription postprocessing function."""
    tokens = trim_eos(tokens)

    if is_target:
        # fix expected bytes, tensorflow.python.framework.ops.EagerTensor found in
        # note_seq.NoteSequence.FromString
        return {
            "unique_id": example["unique_id"][0].numpy(),
            "ref_ns": (
                note_seq.NoteSequence.FromString(example["sequence"][0].numpy())
                if example["sequence"][0]
                else None
            ),
            "ref_tokens": tokens,
        }

    start_time = example["input_times"][0].numpy()
    # Round down to nearest symbolic token step.
    start_time -= start_time % (1 / codec.steps_per_second)

    return {
        "unique_id": example["unique_id"][0].numpy(),
        "raw_inputs": example["raw_inputs"].numpy(),
        "est_tokens": tokens,
        "start_time": start_time,
    }


def postprocess_targets(
    task_dataset_as_numpy,
    task_output_features,
    target_field_name: str = "targets",
):
    """Applies the postprocessing to targets."""
    # Postprocesses the targets here.
    postprocessed_targets = []
    for ex in task_dataset_as_numpy:
        pretokenized_target_field_name = target_field_name + "_pretokenized"
        if pretokenized_target_field_name in ex:
            target = ex[pretokenized_target_field_name]
        else:
            target = task_output_features[target_field_name].vocabulary.decode(
                list(ex[target_field_name])
            )
        if isinstance(target, bytes):
            target = target.decode("utf-8")

        postprocessed_targets.append(
            postprocess(target, example=ex, is_target=True, codec=codec)
        )
    return postprocessed_targets


def actual_compute(
    model_output: np.ndarray,
    task_dataset_as_numpy,
    task_output_features,
    target_field_name: str = "targets",
    cached_targets: Optional[List[str]] = None,
):
    assert isinstance(model_output, np.ndarray) and model_output.ndim == 2, (
        "model_output must be a 2D numpy array, but got %s" % model_output
    )
    values = from_model_output(model_output)

    # Postprocesses the targets here.
    postprocessed_targets = postprocess_targets(
        task_dataset_as_numpy, task_output_features, target_field_name
    )

    metric_fn_kwargs, targets_and_inferences = {}, {}
    metric_fn_kwargs["targets"] = postprocessed_targets
    targets_and_inferences["targets"] = postprocessed_targets

    # We process the model outputs here by the steps below.
    # Step 1: removes padded examples using mask.
    indices_2d, model_output = remove_padding_examples(
        values["indices_2d"],
        values["model_output"],
        values["mask"],
    )

    assert len(postprocessed_targets) == len(indices_2d)

    # Step 2: sorts the model outputs by 2d-indices, namely (shard_id,
    # index_within_shard) to align with targets.
    model_output = globally_sort_model_output(indices_2d, model_output)

    vocab = task_output_features[target_field_name].vocabulary

    predictions = [vocab.decode(tokens) for tokens in model_output]

    targets_and_inferences["output"] = predictions

    # Postprocesses the predictions here.
    postprocessed_predictions = [
        postprocess(p, example=ex, is_target=False, codec=codec)
        for ex, p in zip(task_dataset_as_numpy, predictions)
    ]

    metric_fn_kwargs["predictions"] = postprocessed_predictions
    targets_and_inferences["prediction"] = postprocessed_predictions

    return transcription_metrics(
        **metric_fn_kwargs,
        codec=codec,
        spectrogram_config=spectrogram_config,
        onsets_only=onsets_only,
        use_ties=include_ties,
    )
