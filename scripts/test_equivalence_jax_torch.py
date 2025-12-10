import json
import jax
import numpy as np
import torch
import os
import jax.numpy as jnp
from jax_legacy_model.layers import (
    LayerNorm as LayerNormJax,
    MlpBlock as MlpBlockJax,
    DenseGeneral as DenseGeneralJax,
    MultiHeadDotProductAttention as MultiHeadDotProductAttentionJax,
    Embed as EmbedJax,
    FixedEmbed as FixedEmbedJax,
)
from jax_legacy_model.network import (
    Transformer as TransformerJax,
    Encoder as EncoderJax,
    Decoder as DecoderJax,
    EncoderLayer as EncoderLayerJax,
    DecoderLayer as DecoderLayerJax,
    T5Config as T5ConfigJax,
)
from torch_model.torch_layers import (
    LayerNorm,
    MlpBlock,
    DenseGeneral,
    MultiHeadDotProductAttention,
    Embed,
    FixedEmbed,
)
from torch_model.torch_network import (
    Transformer,
    DecoderLayer,
    EncoderLayer,
    Encoder,
    Decoder,
    T5Config,
)

PROJECT_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_modules_equivalence(torch_module, jax_module, dtype, **inputs):
    """
    Test if two modules (one JAX and one PyTorch) produce the same output on the same input.

    Args:
        torch_module (nn.Module): The PyTorch module.
        jax_module (nn.Module): The JAX module.
        inputs (dict): a dictionary containing the inputs for both modules with keys "torch_inputs" and "jax_inputs".

    Returns:
        bool: True if the outputs are close, False otherwise.
    """
    if dtype == "int":
        torch_input = tuple(
            [torch.tensor(i, dtype=torch.int64) for i in inputs["torch_inputs"]]
        )
        jax_input = tuple([jnp.array(i, dtype=jnp.int64) for i in inputs["jax_inputs"]])
    elif dtype == "float":
        torch_input = tuple(
            [torch.tensor(i, dtype=torch.float32) for i in inputs["torch_inputs"]]
        )
        jax_input = tuple(
            [jnp.array(i, dtype=jnp.float32) for i in inputs["jax_inputs"]]
        )

    torch_output = torch_module(*torch_input)

    # Initialize and convert JAX parameters
    key = jax.random.PRNGKey(0)
    init_params = jax_module.init(key, *jax_input)
    jax_params = torch_module.convert_params_to_jax()
    jax_params = {"params": jax_params}

    # Apply the parameters to the JAX module
    dropout_key = jax.random.PRNGKey(1)
    jax_output = jax_module.apply(jax_params, *jax_input, rngs={"dropout": dropout_key})

    # Check if the outputs are close
    outputs_are_close = jnp.allclose(
        torch_output.detach().numpy(), jax_output, atol=1e-3
    )
    print(
        "Distance between outputs:",
        jnp.linalg.norm(torch_output.detach().numpy() - jax_output),
    )
    print("Norm of torch output:", jnp.linalg.norm(torch_output.detach().numpy()))
    print("Norm of JAX output:", jnp.linalg.norm(jax_output))

    # Print the results
    print("Torch output shape:", torch_output.shape)
    print("JAX output shape:", jax_output.shape)
    print("Outputs are close:", outputs_are_close)
    # print("First 2 elements of the Torch output:", torch_output.detach().numpy()[:2])
    # print("First 2 elements of the JAX output:", jax_output[:2])

    return outputs_are_close


def test_module_equivalence_by_name(module_name: str):
    """
    Tests equivalence between PyTorch and JAX implementations of a given module.

    Args:
        module_name: Name of the module to test (e.g. "LayerNorm", "MlpBlock", etc.)
    """
    # Dictionary mapping module names to their test configurations
    test_configs = {
        "FixedEmbed": {
            "torch_module": FixedEmbed,
            "jax_module": FixedEmbedJax,
            "torch_params": {"features": 1024},
            "jax_params": {"features": 1024},
            "input_type": "int",
            "config_needed": False,
        },
        "Embed": {
            "torch_module": Embed,
            "jax_module": EmbedJax,
            "torch_params": {"num_embeddings": 32000, "features": 1024},
            "jax_params": {"num_embeddings": 32000, "features": 1024},
            "input_type": "int",
            "config_needed": False,
        },
        "LayerNorm": {
            "torch_module": LayerNorm,
            "jax_module": LayerNormJax,
            "torch_params": {"emb_dim": 512},
            "jax_params": {},
            "input_type": "float",
            "config_needed": False,
        },
        "MlpBlock": {
            "torch_module": MlpBlock,
            "jax_module": MlpBlockJax,
            "torch_params": {"input_dim": 512, "intermediate_dropout_rate": 0.0},
            "jax_params": {"intermediate_dropout_rate": 0.0},
            "input_type": "float",
            "config_needed": False,
        },
        "DenseGeneral": {
            "torch_module": DenseGeneral,
            "jax_module": DenseGeneralJax,
            "torch_params": {"input_dim": 512, "features": 1024},
            "jax_params": {"features": 1024},
            "input_type": "float",
            "config_needed": False,
        },
        "MultiHeadDotProductAttention": {
            "torch_module": MultiHeadDotProductAttention,
            "jax_module": MultiHeadDotProductAttentionJax,
            "torch_params": {"num_heads": 8, "head_dim": 64, "input_dim": 512},
            "jax_params": {"num_heads": 8, "head_dim": 64},
            "input_type": "float",
            "config_needed": False,
        },
        "EncoderLayer": {
            "torch_module": EncoderLayer,
            "jax_module": EncoderLayerJax,
            "config_needed": True,
            "input_type": "float",
        },
        "DecoderLayer": {
            "torch_module": DecoderLayer,
            "jax_module": DecoderLayerJax,
            "config_needed": True,
            "input_type": "float",
        },
        "Encoder": {
            "torch_module": Encoder,
            "jax_module": EncoderJax,
            "config_needed": True,
            "input_type": "float",
        },
        "Decoder": {
            "torch_module": Decoder,
            "jax_module": DecoderJax,
            "config_needed": True,
            "input_type": "float",
        },
        "Transformer": {
            "torch_module": Transformer,
            "jax_module": TransformerJax,
            "config_needed": True,
            "input_type": "float",
        },
    }

    if module_name not in test_configs:
        raise ValueError(f"Module {module_name} not found in test configurations")

    config = test_configs[module_name]

    # Load input data
    if config["input_type"] == "int":
        # input_path = os.path.join(PROJECT_PATH, "input_arrays/inputs_int.json")
        # generate a random array of integers
        inputs = np.random.randint(0, 32000, (32, 1024))
        
    else:
        # input_path = os.path.join(PROJECT_PATH, "input_arrays/inputs_float.json")
        inputs = np.random.rand(32, 1024, 512)

    # with open(input_path, "r") as f:
    #     inputs = np.array(json.load(f))

    # Create modules
    if config["config_needed"]:
        conf_torch = T5Config(vocab_size=32000, dropout_rate=0.0)
        conf_jax = T5ConfigJax(vocab_size=32000, dropout_rate=0.0)
        torch_module = config["torch_module"](conf_torch)
        jax_module = config["jax_module"](conf_jax)
    else:
        torch_module = config["torch_module"](**config.get("torch_params", {}))
        jax_module = config["jax_module"](**config.get("jax_params", {}))

    # Prepare inputs based on module type
    if module_name == "Transformer":
        decoder_input_tokens = np.zeros((32, 1024), dtype=np.int64)
        decoder_input_tokens[:, 1] = 1
        decoder_target_tokens = np.zeros((1, 1), dtype=np.int64)
        test_inputs = {
            "torch_inputs": (inputs, decoder_input_tokens, decoder_target_tokens),
            "jax_inputs": (inputs, decoder_input_tokens, decoder_target_tokens),
        }
    elif module_name == "Decoder":
        decoder_input_tokens = np.zeros((32, 1024), dtype=np.int64)
        test_inputs = {
            "torch_inputs": (inputs, decoder_input_tokens),
            "jax_inputs": (inputs, decoder_input_tokens),
        }
    elif module_name == "DecoderLayer" or module_name == "MultiHeadDotProductAttention":
        test_inputs = {"torch_inputs": (inputs, inputs), "jax_inputs": (inputs, inputs)}
    else:
        test_inputs = {"torch_inputs": (inputs,), "jax_inputs": (inputs,)}

    print(f"\nTesting {module_name}...")
    return test_modules_equivalence(
        torch_module, jax_module, dtype=config["input_type"], **test_inputs
    )
    
if __name__ == "__main__":
    # List of all modules to test
    modules = [
        # "FixedEmbed",
        # "Embed",
        # "LayerNorm",
        # "MlpBlock",
        # "DenseGeneral",
        # "MultiHeadDotProductAttention",
        # "EncoderLayer",
        # "DecoderLayer",
        # "Encoder",
        "Decoder",
        "Transformer",
    ]

    # Test each module
    results = {}
    for module in modules:
        try:
            results[module] = test_module_equivalence_by_name(module)
        except Exception as e:
            print(f"Error testing {module}: {str(e)}")
            results[module] = False

    # Print summary
    print("\nTest Results Summary:")
    print("=" * 50)
    for module, result in results.items():
        print(f"{module}: {'PASS' if result else 'FAIL'}")
    print("=" * 50)