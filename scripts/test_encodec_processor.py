from torch_model.encodec_processor import EncodecProcessor
from transformers import AutoProcessor, EncodecModel
import torchaudio

class EncodecProcessorTest():

    def __init__(self):
        self.model = EncodecModel.from_pretrained("facebook/encodec_32khz")
        print(f"{type(self.model)=}")
        self.preprocessor = AutoProcessor.from_pretrained(
            "facebook/encodec_32khz", sampling_rate=32000
        )
        overlap = 0.0
        chunk_length_s = 2.0
        self.model.config.overlap = overlap
        self.model.config.chunk_length_s = chunk_length_s
        self.preprocessor.overlap = overlap
        self.preprocessor.chunk_length_s = chunk_length_s
        self.sample_rate = 32000
        self.model_id = "facebook/encodec_32khz"

        self.encodec_processor = EncodecProcessor(
            model_id=self.model_id,
            model_sample_rate=self.sample_rate,
            chunk_length_s=chunk_length_s,
            overlap=overlap,
        )

    def test_encode_decode_huggingface(self):

        # Load the audio file
        waveform, sample_rate = torchaudio.load("0.wav")

        # Resample to 32kHz if necessary
        if sample_rate != 32000:
            resampler = torchaudio.transforms.Resample(
                orig_freq=sample_rate, new_freq=32000
            )
            waveform = resampler(waveform).squeeze(0)
        # chunk to 2s
        waveform = waveform[:64000]

        inputs = self.preprocessor(
            raw_audio=waveform, return_tensors="pt", sampling_rate=self.sample_rate
        )

        # Encode the input values
        audio_codes, audio_scales = self.model.encode(
            inputs["input_values"], inputs["padding_mask"], return_dict=False
        )

        # Decode the encoded values
        decoded_audio = self.model.decode(
            audio_codes, audio_scales, inputs["padding_mask"], return_dict=False
        )[0]
        normalized_decoded_audio = decoded_audio / decoded_audio.abs().max()
        normalized_inputs = inputs["input_values"] / inputs["input_values"].abs().max()

        # save wav of decoded audio and inputs["input_values"] to compare with the original audio
        torchaudio.save(
            "raw_decoded_0.wav",
            normalized_decoded_audio.squeeze(0).detach(),
            self.sample_rate,
        )
        print("Saved raw_decoded_avicii.wav")
        torchaudio.save(
            "raw_inputs_0.wav",
            normalized_inputs.squeeze(0).detach(),
            self.sample_rate,
        )
        print("Saved raw_inputs_0.wav")

    def test_encode_decode_encodec_processor(self):
        audio_path = "0.wav"
        waveform, sample_rate = torchaudio.load(audio_path)
        sample_rate = 32000
        # Resample to 32kHz if necessary
        if sample_rate != 32000:
            resampler = torchaudio.transforms.Resample(
                orig_freq=sample_rate, new_freq=32000
            )
            waveform = resampler(waveform).squeeze(0)

        # waveform_audio_tensor = ensure_is_torch(waveform, device="cpu")

        # Encode the dummy audio
        audio_codes, padding_mask, audio_scales = self.encodec_processor.encode(
            waveform[0], sample_rate
        )

        # Decode the encoded audio
        decoded_audio = self.encodec_processor.decode(
            audio_codes, audio_scales, padding_mask
        )

        # save wav of decoded audio and inputs["input_values"] to compare with the original audio
        torchaudio.save(
            "decoded_0.wav",
            ensure_is_torch(decoded_audio.detach(), "cpu"),
            self.sample_rate,
        )
        print("Decoded audio saved as 'decoded_0.wav'")
        torchaudio.save(
            "inputs_0.wav",
            ensure_is_torch(waveform.detach(), "cpu"),
            self.sample_rate,
        )
        print("Original audio saved as 'inputs_0.wav'")
        
if __name__ == "__main__":
    test = EncodecProcessorTest()
    test.test_encode_decode_encodec_processor()