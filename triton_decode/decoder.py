"""Greedy decoding with the whole forward pass recorded as one CUDA graph."""

import torch
from transformers import StaticCache

from .attention import NAME, register


class Decoder:
    """Decode one sequence at a time with a Hugging Face causal LM.

    torch.compile does the fusion. The compiled step is then recorded into a
    single CUDA graph, so a token costs one graph replay instead of a trip
    through the guards and wrappers of torch.compile. The graph is recorded once
    and works for any prompt that fits in `max_len` tokens.
    """

    def __init__(self, model, max_len, attn_implementation=NAME):
        register()
        model.set_attn_implementation(attn_implementation)
        self.model, self.max_len = model, max_len
        self.cache = StaticCache(config=model.config, max_cache_len=max_len)
        if any(getattr(layer, "is_sliding", False) for layer in self.cache.layers):
            raise ValueError("sliding window layers are not supported")
        device = model.device
        self._token = torch.zeros(1, 1, dtype=torch.long, device=device)
        self._position = torch.zeros(1, dtype=torch.long, device=device)
        self._record()

    def _forward(self, tokens, positions):
        out = self.model(input_ids=tokens, position_ids=positions[None],
                         past_key_values=self.cache, use_cache=True, logits_to_keep=1)
        return out.logits[:, -1]

    @torch.no_grad()
    def _record(self):
        # Allocates the cache, which has to exist before anything is recorded.
        self._forward(self._token, self._position)
        step = torch.compile(self._forward)
        for _ in range(3):
            self.cache.reset()
            step(self._token, self._position)
        self.cache.reset()
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._logits = step(self._token, self._position)
        self.cache.reset()

    @torch.no_grad()
    def prefill(self, input_ids):
        """Start a new sequence. Returns the logits of the last token."""
        if input_ids.shape[0] != 1:
            raise ValueError("only batch size 1 is supported")
        n = input_ids.shape[1]
        if n >= self.max_len:
            raise ValueError(f"prompt has {n} tokens but max_len is {self.max_len}")
        self.cache.reset()
        self._length = n
        return self._forward(input_ids, torch.arange(n, device=input_ids.device))

    @torch.no_grad()
    def step(self, token):
        """Append one token and return the logits for the next one.

        The returned tensor is overwritten by the next call.
        """
        if self._length >= self.max_len:
            raise ValueError(f"the cache is full ({self.max_len} tokens)")
        self._token.fill_(token) if isinstance(token, int) else self._token.copy_(token)
        self._position.fill_(self._length)
        self._length += 1
        self._graph.replay()
        return self._logits

    def generate(self, input_ids, max_new_tokens, eos_token_id=None):
        """Yield greedily chosen token ids."""
        token = self.prefill(input_ids).argmax(-1).item()
        for i in range(max_new_tokens):
            yield token
            if token == eos_token_id or i + 1 == max_new_tokens:
                return
            token = self.step(token).argmax(-1).item()
