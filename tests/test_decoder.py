"""Whole-model checks on a small randomly initialized Qwen3, no download needed."""

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from triton_decode import Decoder

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
MAX_LEN = 300


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=1000, hidden_size=256, intermediate_size=512, num_hidden_layers=3,
                         num_attention_heads=8, num_key_value_heads=4, head_dim=64)
    return Qwen3ForCausalLM(config).to("cuda", torch.float16).eval()


@pytest.fixture(scope="module")
def decoder(model):
    return Decoder(model, MAX_LEN)


def full_forward(model, ids):
    model.set_attn_implementation("sdpa")
    with torch.no_grad():
        return model(input_ids=ids, use_cache=False).logits[0]


# The same recorded graph has to work for prompts of different lengths, in any order.
@pytest.mark.parametrize("prompt_len", [5, 200, 64, 1])
def test_steps_match_full_forward(model, decoder, prompt_len):
    torch.manual_seed(prompt_len)
    ids = torch.randint(0, 1000, (1, prompt_len + 40), device="cuda")
    model.set_attn_implementation("triton_decode")
    logits = [decoder.prefill(ids[:, :prompt_len]).clone()]
    logits += [decoder.step(ids[:, i:i + 1]).clone() for i in range(prompt_len, ids.shape[1])]
    want = full_forward(model, ids)[prompt_len - 1:]
    assert (torch.cat(logits).float() - want.float()).abs().max() < 0.02


def test_fills_the_cache_exactly(model, decoder):
    model.set_attn_implementation("triton_decode")
    ids = torch.randint(0, 1000, (1, MAX_LEN - 2), device="cuda")
    assert len(list(decoder.generate(ids, 3))) == 3
    with pytest.raises(ValueError, match="full"):
        decoder.step(0)


def test_rejects_bad_prompts(decoder):
    with pytest.raises(ValueError, match="batch size 1"):
        decoder.prefill(torch.zeros(2, 4, dtype=torch.long, device="cuda"))
    with pytest.raises(ValueError, match="max_len"):
        decoder.prefill(torch.zeros(1, MAX_LEN, dtype=torch.long, device="cuda"))
