"""Benchmark scenarios shared by every engine (mine, PyTorch reference, vLLM).

Standard library only: this file is imported both from the project venv and
from the isolated vLLM environment.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

# Qwen3 tokenizer: ids below this are ordinary tokens, 151643+ are special
# (<|endoftext|>, <|im_start|>, ...). config.vocab_size (151936) is padded.
FIRST_SPECIAL_TOKEN = 151643


@dataclass(frozen=True)
class Scenario:
    name: str
    prompt_len: int
    output_len: int
    batch: int = 1


# Add your own here; names must be unique.
SCENARIOS = [
    Scenario("chat", prompt_len=128, output_len=256),
    Scenario("long_prompt", prompt_len=2048, output_len=128),
    Scenario("long_context_decode", prompt_len=8192, output_len=256),
    *[Scenario(f"batch_sweep_b{b}", prompt_len=128, output_len=128, batch=b) for b in (1, 4, 16, 32)],
    *[Scenario(f"first_token_p{p}", prompt_len=p, output_len=1) for p in (32, 512, 4096)],
]


def get_scenarios(names: str | None) -> list[Scenario]:
    """'chat,batch_sweep_b4' -> those scenarios; None or 'all' -> every scenario.
    A prefix also works: 'batch_sweep' -> all four batch sizes."""
    if names in (None, "", "all"):
        return list(SCENARIOS)
    picked = []
    for want in names.split(","):
        hits = [s for s in SCENARIOS if s.name == want or s.name.startswith(want)]
        if not hits:
            raise SystemExit(f"unknown scenario {want!r}; have: {[s.name for s in SCENARIOS]}")
        picked += [s for s in hits if s not in picked]
    return picked


def make_prompts(scenario: Scenario, run: int, seed: int = 0) -> list[list[int]]:
    """Token-id prompts of exactly scenario.prompt_len tokens, one per batch item.

    Every engine gets the same ids for the same (scenario, run). Each run and each
    request is different, so vLLM's prefix cache can't reuse an earlier prompt.
    Content doesn't change the speed of a dense model, so random ordinary tokens are fine.
    Use negative run numbers for warm-up.
    """
    rng = random.Random(f"{seed}/{scenario.name}/{run}")
    return [[rng.randrange(FIRST_SPECIAL_TOKEN) for _ in range(scenario.prompt_len)]
            for _ in range(scenario.batch)]
