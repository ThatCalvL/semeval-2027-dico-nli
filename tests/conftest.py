import os

# Tests run on the CPU, so they never compete with a training run for GPU memory.
# An empty value would not hide the GPU on Windows.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "4")  # tiny models run faster on few threads

import pytest  # noqa: E402
import torch  # noqa: E402
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM  # noqa: E402


@pytest.fixture(scope="session")
def translator_config(tmp_path_factory):
    """Settings for a small random language model that is just large enough to learn a few phrases on the CPU."""
    folder = tmp_path_factory.mktemp("small")
    tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Qwen3ForCausalLM")
    torch.manual_seed(0)
    sizes = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4, head_dim=16, initializer_range=0.2)
    Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tokenizer), **sizes)).save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    return {
        "name": "tiny-translator",
        "model": str(folder),
        "lr": 1e-2,
        "epochs": 40,
        "batch_size": 4,
        "lora_r": 16,
        "prompt": "{lang} to English: {text}",
    }
