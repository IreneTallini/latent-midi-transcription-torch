# Copyright 2024 The jax_legacy_model.utils Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Transcription preprocessors."""

import torch
import torchaudio

from transformers import AutoProcessor, EncodecModel

from utils.utils import ensure_is_numpy, ensure_is_torch


class EncodecProcessor:
    """Processor for encoding audio with an encodec model."""

    def __init__(
        self,
        model_id: str,
        model_sample_rate: int,
        chunk_length_s: float = 2.0,
        overlap: float = 0.0,
    ):
        self.model = EncodecModel.from_pretrained(model_id)
        print(f"{type(self.model)=}")
        self.processor = AutoProcessor.from_pretrained(
            model_id, sampling_rate=model_sample_rate
        )
        self.out_sample_rate = model_sample_rate
        self.chunk_length_s = chunk_length_s
        self.embedding_dim = int(self.chunk_length_s * 50)
        self.overlap = overlap
        self.model.config.overlap = overlap
        self.model.config.chunk_length_s = chunk_length_s
        self.processor.overlap = overlap
        self.processor.chunk_length_s = chunk_length_s
        self.vocab_size = self.model.config.codebook_size

    def encode(self, waveform, sample_rate):
        """
        Encode audio with the encodec model.

        Parameters:
        audio (numpy.ndarray or torch.Tensor): The audio to be encoded. If it is not a numpy array, it will be converted to one.

        Returns:
        code (tf.Tensor): The encoded audio codes reshaped to (-1, 4 * 50 * chunk_length_s).
        padding_mask (tf.Tensor): The padding mask corresponding to the input audio.
        scales (numpy.ndarray): The audio scales obtained during encoding.

        """
        assert waveform.ndim == 1, "Audio should be 1D."
        if sample_rate != self.out_sample_rate:
            resampler = torchaudio.transforms.Resample(
                orig_freq=sample_rate, new_freq=self.out_sample_rate
            )
            waveform = resampler(waveform).squeeze(0)

        inputs = self.processor(
            raw_audio=waveform, return_tensors="pt", sampling_rate=self.out_sample_rate
        )

        audio_codes, audio_scales = self.model.encode(
            inputs["input_values"], inputs["padding_mask"], return_dict=False
        )

        padding_mask = inputs["padding_mask"]

        return audio_codes, padding_mask, audio_scales

    def decode(self, code_flat, scales, padding_mask):
        """
        Decode encoded audio with the encodec model.

        Parameters:
        code_flat (numpy.ndarray or torch.Tensor): The flattened encoded audio codes.
        scales (numpy.ndarray): The audio scales obtained during encoding.
        padding_mask (torch.Tensor): The padding mask corresponding to the input audio.

        Returns:
        numpy.ndarray: The decoded audio.
        """
        code = ensure_is_numpy(code_flat).reshape(-1, 1, 4, self.embedding_dim)
        # change it to torch tensor and convert it to int32
        code_torch = ensure_is_torch(code, device="cpu").to(torch.int32)
        audio = self.model.decode(
            code_torch, audio_scales=scales, padding_mask=padding_mask
        ).audio_values.squeeze(0)
        return audio
