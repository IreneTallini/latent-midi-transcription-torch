from dataclasses import dataclass
import pickle
from typing import List, Optional, Tuple, Union
from transformers import PreTrainedModel, PretrainedConfig, GenerationMixin
from transformers.modeling_outputs import BaseModelOutput
import torch
from torch import nn
from torch_model.torch_network import Decoder, Encoder, T5Config
from torch.utils.data import Dataset
from transformers.modeling_outputs import Seq2SeqLMOutput


class TransformerConfig(PretrainedConfig):
    model_type = "transformer"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.vocab_size = kwargs.get("vocab_size", 32000)
        self.emb_dim = kwargs.get("emb_dim", 512)
        self.num_heads = kwargs.get("num_heads", 8)
        self.num_encoder_layers = kwargs.get("num_encoder_layers", 6)
        self.num_decoder_layers = kwargs.get("num_decoder_layers", 6)
        self.head_dim = kwargs.get("head_dim", 64)
        self.mlp_dim = kwargs.get("mlp_dim", 2048)
        self.mlp_activations = kwargs.get("mlp_activations", ("relu",))
        self.dropout_rate = kwargs.get("dropout_rate", 0.1)
        self.logits_via_embedding = kwargs.get("logits_via_embedding", False)
        self.dtype = kwargs.get("dtype", torch.float32)
        self.bos_token_id = kwargs.get("bos_token_id", 0)
        self.eos_token_id = kwargs.get("eos_token_id", 1)
        self.is_encoder_decoder = kwargs.get("is_encoder_decoder", True)
        self.pad_token_id = kwargs.get("pad_token_id", 0)


class T5ForConditionalGeneration(PreTrainedModel, GenerationMixin):
    """T5 model wrapper for conditional generation, with encoder and decoder modules."""

    def __init__(self, config: TransformerConfig):
        super().__init__(config)
        self.encoder = Encoder(config)
        self.decoder = Decoder(config)

    def get_encoder(self):
        return self.encoder

    def get_decoder(self):
        return self.decoder

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        decoder_input_ids: Optional[torch.LongTensor] = None,
        decoder_attention_mask: Optional[torch.BoolTensor] = None,
        head_mask: Optional[torch.FloatTensor] = None,
        decoder_head_mask: Optional[torch.FloatTensor] = None,
        cross_attn_head_mask: Optional[torch.Tensor] = None,
        encoder_outputs: Optional[Tuple[Tuple[torch.Tensor]]] = None,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor]]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        decoder_inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
    ) -> Union[Tuple[torch.FloatTensor], Seq2SeqLMOutput]:
        """Forward pass for conditional generation.

        Args:
            input_ids: Encoder input token IDs.
            attention_mask: Encoder attention mask.
            decoder_input_ids: Decoder input token IDs.
            labels: If provided, will be used to compute training loss.
            # ...existing arguments...

        Returns:
            A Seq2SeqLMOutput instance containing the logits and optional loss.
        """
        
        # Encode if needed (training, first prediction pass)
        if encoder_outputs is None:
            encoder_outputs = self.encoder(
                encoder_input_ids=input_ids,
                encoder_input_embeds=inputs_embeds,
                encoder_mask=attention_mask,
                inputs_embeds=inputs_embeds,
                head_mask=head_mask,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                decode=labels is None,
            )
        if not isinstance(encoder_outputs, BaseModelOutput):
            encoder_outputs = BaseModelOutput(
                last_hidden_state=encoder_outputs,
            )

        hidden_states = encoder_outputs.last_hidden_state

        if (
            labels is not None
            and decoder_input_ids is None
            and decoder_inputs_embeds is None
        ):
            # get decoder inputs from shifting lm labels to the right
            decoder_input_ids = self._shift_right(labels)

        # Define a mask that is True for all positions we want to set probabilities to zero for
        seq_len = decoder_input_ids.size(1)
        all_ones = torch.ones(seq_len, seq_len, device=self.device)
        autoregressive_decoder_mask = torch.triu(all_ones, diagonal=1).bool()
        decoder_mask = autoregressive_decoder_mask
        
        # do an and with the decoder attention mask if it exists
        if decoder_attention_mask is not None:
            assert autoregressive_decoder_mask.shape == decoder_attention_mask.shape, (
                autoregressive_decoder_mask.shape,
                decoder_attention_mask.shape,
            )
            decoder_mask = autoregressive_decoder_mask & decoder_attention_mask
        
        # Decode
        logits = self.decoder(
            decoder_input_tokens=decoder_input_ids,
            decoder_mask=decoder_mask,
            inputs_embeds=decoder_inputs_embeds,
            past_key_values=past_key_values,
            encoder_hidden_states=hidden_states,
            encoder_attention_mask=attention_mask,
            head_mask=decoder_head_mask,
            cross_attn_head_mask=cross_attn_head_mask,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
            # kwargs added by irene
            decode=labels is None,
        )

        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            labels = labels.to(logits.device)
            loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))

        return Seq2SeqLMOutput(
            loss=loss,
            logits=logits,
        )

    def _shift_right(self, labels: torch.Tensor):
        """Shift labels to the right for autoregressive decoding."""
        return torch.nn.functional.pad(
            labels, (1, 0), value=self.config.pad_token_id
        )[:, :-1]
        
    def prepare_decoder_input_ids_from_labels(self, labels: torch.Tensor):
        return self._shift_right(labels)


# class ContinuousInputsEncDecFeatureConverter:
#     """Feature converter for an encoder-decoder with continuous inputs."""

#     TASK_FEATURES = {
#         "inputs": {"dtype": torch.float32, "rank": 2},
#         "targets": {"dtype": torch.int32},
#     }
#     MODEL_FEATURES = {
#         "encoder_input_tokens": {"dtype": torch.float32, "rank": 2},
#         "decoder_target_tokens": {"dtype": torch.int32},
#         "decoder_input_tokens": {"dtype": torch.int32},
#         "decoder_loss_weights": {"dtype": torch.int32},
#     }
#     PACKING_FEATURE_DTYPES = {
#         "encoder_segment_ids": torch.int32,
#         "decoder_segment_ids": torch.int32,
#         "encoder_positions": torch.int32,
#         "decoder_positions": torch.int32,
#     }

#     def __init__(self, pack=False):
#         self.pack = pack

#     def _convert_features(self, data: List, task_feature_lengths: dict) -> Dataset:
#         """Convert the dataset to be fed to the encoder-decoder model."""

#         def convert_example(features: dict) -> dict:
#             # targets_segment_id is present only for a packed dataset.
#             decoder_input_tokens = self.make_autoregressive_inputs(
#                 features["targets"],
#                 sequence_id=features.get("targets_segment_ids", None),
#             )

#             d = {
#                 "encoder_input_tokens": features["inputs"],
#                 "decoder_target_tokens": features["targets"],
#                 "decoder_input_tokens": decoder_input_tokens,
#                 # Loss is computed for all but the padding positions.
#                 "decoder_loss_weights": self.non_padding_position(features["targets"]),
#             }

#             if self.pack:
#                 d["encoder_segment_ids"] = features["inputs_segment_ids"]
#                 d["decoder_segment_ids"] = features["targets_segment_ids"]
#                 d["encoder_positions"] = features["inputs_positions"]
#                 d["decoder_positions"] = features["targets_positions"]

#             return d

#         # Adjust dataset processing for PyTorch
#         data = self._pack_or_pad(data, task_feature_lengths)
#         data = map(convert_example, data)
#         return list(data)

#     def get_model_feature_lengths(self, task_feature_lengths: dict) -> dict:
#         """Define the length relationship between input and output features."""
#         encoder_length = task_feature_lengths["inputs"]
#         decoder_length = task_feature_lengths["targets"]

#         model_feature_lengths = {
#             "encoder_input_tokens": encoder_length,
#             "decoder_target_tokens": decoder_length,
#             "decoder_input_tokens": decoder_length,
#             "decoder_loss_weights": decoder_length,
#         }
#         if self.pack:
#             model_feature_lengths["encoder_segment_ids"] = encoder_length
#             model_feature_lengths["decoder_segment_ids"] = decoder_length
#             model_feature_lengths["encoder_positions"] = encoder_length
#             model_feature_lengths["decoder_positions"] = decoder_length

#         return model_feature_lengths

#     def make_autoregressive_inputs(
#         self,
#         targets: torch.Tensor,
#         sequence_id: torch.Tensor = None,
#         output_dtype: Optional[torch.dtype] = None,
#         bos_id: int = 0,
#     ) -> torch.Tensor:
#         """Generate inputs for an autoregressive model by shifting the targets."""

#         output_dtype = output_dtype or targets.dtype
#         if (
#             sequence_id is not None
#             and not sequence_id.dtype.is_floating_point
#             and not sequence_id.dtype.is_integer
#         ):
#             raise ValueError(
#                 "The sequence_id should be integer-valued tensors for a packed dataset."
#             )
#         if sequence_id is not None and targets.dim() > 1:
#             raise ValueError(
#                 f"Only 1-D sequences are supported with packing. Got a packed {targets.dim()}-D sequence."
#             )

#         inputs = self._shift_right_by_one(targets, bos_id)
#         if inputs.dtype != output_dtype:
#             inputs = inputs.type(output_dtype)

#         if sequence_id is not None:
#             not_first_in_sequence = sequence_id == self._shift_right_by_one(sequence_id)
#             not_first_in_sequence = not_first_in_sequence.type(output_dtype)
#             first_ids = (1 - not_first_in_sequence) * bos_id
#             inputs = inputs * not_first_in_sequence + first_ids
#         return inputs

#     def _shift_right_by_one(
#         self, tensor: torch.Tensor, bos_id: int = 0
#     ) -> torch.Tensor:
#         """Shift the input tensor to the right by one position without wrapping."""

#         if not (
#             torch.is_floating_point(tensor)
#             or tensor.dtype
#             in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
#         ):
#             raise ValueError(f"Only numeric types are supported. Got: {tensor.dtype}")

#         rolled = torch.roll(tensor, shifts=1, dims=0)
#         mask = torch.ones_like(tensor, dtype=tensor.dtype)
#         mask[0] = 0
#         shifted = rolled * mask + (1 - mask) * bos_id
#         return shifted

#     def non_padding_position(
#         self, tensor: torch.Tensor, dtype: torch.dtype = torch.int32, pad_id: int = 0
#     ) -> torch.Tensor:
#         """Return a tensor with 1 on non-padding and 0 on padding positions."""
#         return (tensor != pad_id).to(dtype)

#     def _pack_or_pad(self, data: List, packed_lengths: dict) -> Dataset:
#         """Trim/pad to packed_lengths and optionally pack the input dataset."""
#         if self.pack:
#             dataset = self.trim_and_pack_dataset(data, packed_lengths)
#         else:
#             dataset = self.trim_and_pad_dataset(data, packed_lengths)
#         return dataset

#     def trim_and_pad_dataset(self, data: List, feature_lengths: dict) -> Dataset:
#         """Trim and pad features in the dataset to `feature_lengths`."""

#         def _trim_and_pad(features: dict) -> dict:
#             trimmed_padded = {}
#             for k, t in features.items():
#                 if k not in feature_lengths:
#                     trimmed_padded[k] = t
#                     continue
#                 length_k = feature_lengths[k]
#                 t = t[:length_k]
#                 pad_amt = length_k - t.shape[0]
#                 if pad_amt > 0:
#                     # handle padding for 1D and 2D tensors
#                     if t.dim() == 1:
#                         padding = (0, pad_amt)
#                     else:
#                         padding = (0, 0) + (0, pad_amt) + (0, 0) * (t.dim() - 2)
#                     t = torch.nn.functional.pad(t, padding, value=0)
#                 trimmed_padded[k] = t
#             return trimmed_padded

#         padded_data = [_trim_and_pad(features) for features in data]
#         return padded_data

#     def trim_and_pack_dataset(self, dataset: Dataset, feature_lengths: dict) -> Dataset:
#         """Creates a 'packed' version of a dataset on-the-fly.

#         This replaces the need to create a separate "packed" version of a dataset.

#         Each example in the output dataset represents several examples from the
#         input dataset.

#         For each key in the input dataset that exists in `feature_lengths`, two
#         additional keys are created:
#             <key>_segment_ids: an int32 tensor identifying the parts representing the
#             original example.
#             <key>_positions: an int32 tensor identifying the position within the
#             original example.

#         Features not in `feature_lengths` will be removed.

#         Args:
#             dataset: a list of dictionaries representing the dataset.
#             feature_lengths: map from feature key to final length. Other features will
#             be discarded.

#         Returns:
#             A packed dataset as a list of dictionaries.
#         """
#         packed_dataset = []
#         max_length = max(feature_lengths.values())

#         # Initialize buffers
#         buffers = {k: [] for k in feature_lengths.keys()}
#         segment_ids = {k + "_segment_ids": [] for k in feature_lengths.keys()}
#         positions = {k + "_positions": [] for k in feature_lengths.keys()}
#         current_lengths = {k: 0 for k in feature_lengths.keys()}
#         segment_id = 1  # Start segment IDs from 1

#         for features in dataset:
#             # Trim features to feature_lengths
#             trimmed_features = {}
#             for k in feature_lengths.keys():
#                 if k in features:
#                     trimmed_features[k] = features[k][: feature_lengths[k]]
#                 else:
#                     raise ValueError(f"Feature '{k}' not found in dataset.")

#             # Check if adding this example exceeds max length
#             exceeds_length = False
#             for k in feature_lengths.keys():
#                 if (
#                     current_lengths[k] + trimmed_features[k].shape[0]
#                     > feature_lengths[k]
#                 ):
#                     exceeds_length = True
#                     break

#             if exceeds_length:
#                 # Pack current buffers
#                 packed_example = {}
#                 for k in feature_lengths.keys():
#                     # Concatenate data
#                     data = torch.cat(buffers[k], dim=0)
#                     seg_ids = torch.cat(segment_ids[k + "_segment_ids"], dim=0)
#                     pos = torch.cat(positions[k + "_positions"], dim=0)

#                     # Pad to feature length
#                     length = feature_lengths[k]
#                     if data.shape[0] < length:
#                         pad_size = (length - data.shape[0],) + data.shape[1:]
#                         data = torch.cat(
#                             [data, torch.zeros(pad_size, dtype=data.dtype)], dim=0
#                         )
#                         seg_ids = torch.cat(
#                             [
#                                 seg_ids,
#                                 torch.zeros(
#                                     length - seg_ids.shape[0], dtype=seg_ids.dtype
#                                 ),
#                             ],
#                             dim=0,
#                         )
#                         pos = torch.cat(
#                             [pos, torch.zeros(length - pos.shape[0], dtype=pos.dtype)],
#                             dim=0,
#                         )

#                     packed_example[k] = data
#                     packed_example[k + "_segment_ids"] = seg_ids
#                     packed_example[k + "_positions"] = pos

#                 packed_dataset.append(packed_example)

#                 # Reset buffers
#                 buffers = {k: [] for k in feature_lengths.keys()}
#                 segment_ids = {k + "_segment_ids": [] for k in feature_lengths.keys()}
#                 positions = {k + "_positions": [] for k in feature_lengths.keys()}
#                 current_lengths = {k: 0 for k in feature_lengths.keys()}
#                 segment_id = 1  # Reset segment ID

#             # Add trimmed features to buffers
#             for k in feature_lengths.keys():
#                 data = trimmed_features[k]
#                 length = data.shape[0]

#                 buffers[k].append(data)
#                 current_lengths[k] += length

#                 seg_id_tensor = torch.full((length,), segment_id, dtype=torch.int32)
#                 position_tensor = torch.arange(length, dtype=torch.int32)

#                 segment_ids[k + "_segment_ids"].append(seg_id_tensor)
#                 positions[k + "_positions"].append(position_tensor)

#             segment_id += 1  # Increment segment ID for next example

#         # Pack any remaining data
#         if any(len(buf) > 0 for buf in buffers.values()):
#             packed_example = {}
#             for k in feature_lengths.keys():
#                 data = torch.cat(buffers[k], dim=0)
#                 seg_ids = torch.cat(segment_ids[k + "_segment_ids"], dim=0)
#                 pos = torch.cat(positions[k + "_positions"], dim=0)

#                 length = feature_lengths[k]
#                 if data.shape[0] < length:
#                     pad_size = (length - data.shape[0],) + data.shape[1:]
#                     data = torch.cat(
#                         [data, torch.zeros(pad_size, dtype=data.dtype)], dim=0
#                     )
#                     seg_ids = torch.cat(
#                         [
#                             seg_ids,
#                             torch.zeros(length - seg_ids.shape[0], dtype=seg_ids.dtype),
#                         ],
#                         dim=0,
#                     )
#                     pos = torch.cat(
#                         [pos, torch.zeros(length - pos.shape[0], dtype=pos.dtype)],
#                         dim=0,
#                     )

#                 packed_example[k] = data
#                 packed_example[k + "_segment_ids"] = seg_ids
#                 packed_example[k + "_positions"] = pos

#             packed_dataset.append(packed_example)

#         return packed_dataset
