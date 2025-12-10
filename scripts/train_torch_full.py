from pathlib import Path
import numpy as np

import torch
from tqdm import tqdm
from torch_model.encodec_processor import EncodecProcessor
from torch_model import vocabularies
from torch_model.torch_dataset import GeneralAudioDataset
from torch_model.torch_models import TransformerConfig, T5ForConditionalGeneration


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
vocab_config = vocabularies.VocabularyConfig(num_velocity_bins=1)
codec = vocabularies.build_codec(vocab_config)
sequence_length = {"inputs": 100, "targets": 1024}

### Audio Encoder config ###
sample_rate = 32000 # loaded dataset is internally resampled to sample_rate
model_name = f"facebook/encodec_{sample_rate // 1000}khz"
chunk_length_s=2.0
overlap=0.0

### Datatset Config ###
path = Path("torch_datasets/guitarset")

##############################################################################
# Main script: add task, load dataset, iterate
##############################################################################


if __name__ == "__main__":

    
    ### Dataset ###
    audio_encoder = EncodecProcessor(
        model_id=model_name,
        model_sample_rate=sample_rate,
        chunk_length_s=chunk_length_s,
        overlap=overlap,
    )
    
    encodec_voc_size = audio_encoder.vocab_size
    midi_vocab = vocabularies.vocabulary_from_codec(codec)
    config = TransformerConfig(
        vocab_size=encodec_voc_size,
        dtype=torch.float32,
        emb_dim=512,
        num_heads=6,
        num_encoder_layers=8,
        num_decoder_layers=8,
        head_dim=64,
        mlp_dim=1024,
        mlp_activations=("gelu", "linear"),
        dropout_rate=0.0,
        bos_token_id=-1,
        eos_token_id=midi_vocab.eos_id,
        is_encoder_decoder=True,
        pad_token_id=midi_vocab.pad_id,
        use_tokens=True,
        codebook_interleaving_pattern = "unroll",
        codebook_blank_token = encodec_voc_size, # add a token for the special token
    )
    
    # Model setup
    model = T5ForConditionalGeneration(config=config)
    model = model.to(device)  # Move model to the correct device
        
    dataset = GeneralAudioDataset(
        path=path, sample_rate=sample_rate, split="train",
        audio_encoder=audio_encoder, codec=codec,
    )
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=0
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    num_epochs = 5    
    for epoch in range(num_epochs):
        model.train()
        with tqdm(enumerate(dataloader), total=len(dataloader), desc=f"Epoch {epoch+1}/{num_epochs}") as pbar:
            for i, batch in pbar:
                optimizer.zero_grad()
                # Perform forward pass, compute loss, backprop, and optimizer step
                output = model(
                    input_ids=batch["inputs"].to(device),
                    labels=batch["targets"].to(device),
                )
                output.loss.backward()
                optimizer.step()
                pbar.set_postfix(loss=output.loss.item())

