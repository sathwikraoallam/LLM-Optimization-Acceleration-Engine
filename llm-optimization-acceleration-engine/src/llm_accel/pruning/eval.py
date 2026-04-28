from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from llm_accel.training.synth_data import make_synth_batch


@dataclass(frozen=True)
class EvalResult:
    loss: float
    tokens: int


@torch.no_grad()
def eval_synth_next_token_loss(
    *,
    model: torch.nn.Module,
    steps: int,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    device: torch.device,
    seed: int,
) -> EvalResult:
    model.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    total_loss = 0.0
    total_tokens = 0
    for _ in range(steps):
        batch = make_synth_batch(
            batch_size=batch_size,
            seq_len=seq_len,
            vocab_size=vocab_size,
            device=device,
            generator=gen,
        )
        logits = model(batch.input_ids)
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            batch.labels.view(-1),
            reduction="mean",
        )
        total_loss += float(loss.item())
        total_tokens += int(batch.input_ids.numel())
    return EvalResult(loss=total_loss / max(steps, 1), tokens=total_tokens)

