import note_seq
import numpy as np
from jax_legacy_model.jax_utils import metrics_utils
import torch
import tensorflow as tf


def save_output_to_midi(indexed_midi_filename, predictions, codec, encoding_spec):
    def postprocess(tokens):
        return {
            "est_tokens": tokens,
            "start_time": 0.0,
            # Internal MT3 code expects raw inputs, not used here.
            "raw_inputs": [],
        }
        
    predictions = postprocess(predictions)
    result_ns = metrics_utils.event_predictions_to_ns(
        [predictions],
        codec=codec,
        encoding_spec=encoding_spec,
    )
    midi = result_ns["est_ns"]

    note_seq.sequence_proto_to_midi_file(midi, indexed_midi_filename)

def ensure_is_numpy(array):
    if not isinstance(array, np.ndarray):
        # first detach from gpu if necessary
        if isinstance(array, torch.Tensor):
            array = array.detach().cpu().numpy()
        elif isinstance(array, tf.Tensor):
            array = array.numpy()
        else:
            raise ValueError(f"Expected torch of tf array, got {type(array)}")
    return array

def ensure_is_torch(array, device):
    if not isinstance(array, torch.Tensor):
        array = ensure_is_numpy(array)
        array = torch.tensor(array, device=device, dtype=torch.float32)
    return array