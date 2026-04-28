from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SynthBatch:
    input_ids: torch.Tensor  # [B, T] int64
    labels: torch.Tensor  # [B, T] int64


def make_synth_batch(
    *,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    device: torch.device,
    generator: torch.Generator,
) -> SynthBatch:
    # Create a deterministic pseudo-language task: next token is (token + 1) mod vocab,
    # with a bit of noise for non-triviality.
    x = torch.randint(vocab_size, (batch_size, seq_len), generator=generator, device=device)
    noise = torch.randint(0, 4, (batch_size, seq_len), generator=generator, device=device)
    x = (x + noise) % vocab_size
    y = (x + 1) % vocab_size
    return SynthBatch(input_ids=x.to(torch.long), labels=y.to(torch.long))

