import json
import jax
import jax.numpy as jnp
import torch
import random
import os
import numpy as np
from t5x import checkpoints
from transformers import (
    T5ForConditionalGeneration,
    T5Config,
)

from jax_legacy_model.network import Transformer

from utils.utils import convert_t5x_to_hf_checkpoint

### SCRIPT THAT COMPARES LOGITS OF JAX AND HUGGING FACE T5 MODEL ###

PROJECT_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Set random seeds for reproducibility
torch.manual_seed(0)
random.seed(0)
np.random.seed(0)

# Prese dal codice di evaluation quindi sono giuste
config = T5Config(
    vocab_size=1536,
    dtype="float32",
    emb_dim=512,
    num_heads=6,
    num_encoder_layers=8,
    num_decoder_layers=8,
    num_layers=8,
    head_dim=64,
    mlp_dim=1024,
    mlp_activations=("gelu", "linear"),
    dropout_rate=0.0,
    logits_via_embedding=False,
)

ckpt_path = os.path.join(PROJECT_PATH, "checkpoints/mt3/checkpoint_0")
t5x_params = checkpoints.load_t5x_checkpoint(ckpt_path)

flax_params = {"params": t5x_params["target"]}

# read input embeddings
input_file = os.path.join(PROJECT_PATH, "input_arrays/enc_input_ids.json")
with open(input_file, "r") as f:
    input_embed_torch = torch.tensor(json.load(f))
    input_embed_jax = jnp.array(input_embed_torch.numpy())


## HUGGING FACE MODEL ##
mapped_weights_dict = convert_t5x_to_hf_checkpoint(t5x_params, config)

# hf_model = T5ForConditionalGeneration(config)
hf_model_legacy = T5ForConditionalGeneration.from_pretrained("google/t5-v1_1-small")
conf = hf_model_legacy.config
conf.vocab_size = config.vocab_size
hf_model = T5ForConditionalGeneration(conf)

# Disable dropout in the HF model
hf_model.eval()

# # Load mapped weights into the Hugging Face model
hf_model.load_state_dict(
    mapped_weights_dict, strict=False
)  # strict=False to allow partial loading if necessary

hf_out = hf_model(
    inputs_embeds=input_embed_torch,
    decoder_input_ids=torch.tensor([[1]]),
    output_hidden_states=True,
    return_dict=True,
)

# save output to file, avoiding the problem that tensors are not serializable, need to check if it is a tensor
output_file = os.path.join(PROJECT_PATH, "output/hf_logits.json")
logits = hf_out["logits"].detach().numpy()
with open(output_file, "w") as f:
    json.dump(logits.tolist(), f)  # Convert ndarray to list
print("Saved HF logits")

## JAX MODEL ##
# inputs I found in the evaluation code
decoder_input_tokens = jnp.zeros((1, 1024))
decoder_input_tokens = decoder_input_tokens.at[0, 1].set(1)
# decoder_input_tokens = jnp.array([[1]])
decoder_target_tokens = jnp.zeros((1, 1))

jax_net = Transformer(config)

# Reset global JAX random key
jax.random.PRNGKey(0)
key = jax.random.PRNGKey(0)
dropout_key = jax.random.PRNGKey(1)
init_params = jax_net.init(
    key, input_embed_jax, decoder_input_tokens, decoder_target_tokens
)

jax_logits, jax_encoding = jax_net.apply(
    flax_params,
    input_embed_jax,
    decoder_input_tokens,
    decoder_target_tokens,
    mutable=["cache"],
    # rngs={"dropout": dropout_key},
    decode=True,
    enable_dropout=False,
)

# save logits to file
output_file = os.path.join(PROJECT_PATH, "output/jax_logits.json")
with open(output_file, "w") as f:
    json.dump(jax_logits[0, 1, :].tolist(), f)
print("Saved JAX logits")

# compute average absolute difference between JAX and HF logits
jax_logits = jnp.array(jax_logits[0, 1, :])
hf_logits = jnp.array(logits[0, 0, :])
diff = jnp.abs(jax_logits - hf_logits)
avg_diff = jnp.mean(diff)
print("Average absolute difference between JAX and HF logits:", avg_diff)

# compute the max and min difference
max_diff = jnp.max(diff)
min_diff = jnp.min(diff)
print("Max difference between JAX and HF logits:", max_diff)
print("Min difference between JAX and HF logits:", min_diff)

# now take the  first 20 argmax and compare
jax_argmax = jnp.argsort(jax_logits)[::-1][:10]
hf_argmax = jnp.argsort(hf_logits)[::-1][:10]
print("JAX argmax:", jax_argmax)
print("HF argmax:", hf_argmax)
# compute the intersection
intersection = jnp.intersect1d(jax_argmax, hf_argmax)
print("Intersection of argmax:", intersection)
jax_argmax = jnp.argmax(jax_logits)
hf_argmax = jnp.argmax(hf_logits)
print("Argmax JAX logits:", jax_argmax)
print("Argmax HF logits:", hf_argmax)
