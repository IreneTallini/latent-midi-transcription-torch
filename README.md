# latent-midi-transcription-torch
Converts https://github.com/magenta/mt3 in torch. Right now I'm using the branch conversion_T5_torch.

## Install
```
apt-get update
apt-get install libfluidsynth3 build-essential libasound2-dev libjack-dev
pip install -r requirements.txt
pip install jax[cuda12]
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```


## Usage
### scripts folder
Run `evaluate_jax_seqio.py` and `evaluate_torch_seqio.py` to compare the metrics for the jax and torch model.

### jax_legacy_model folder
Contains the necessary code to reproduce the model in https://github.com/magenta/mt3.

### torch_model folder
`torch_layers.py` and `torch_network.py` contain models in `jax_legacy_model/layers.py` and `jax_legacy_model/network.py` rewritten in torch. `torch_models.py` contains the module `T5ForConditionalGeneration` needed for beam search, adapted from huggingface T5.