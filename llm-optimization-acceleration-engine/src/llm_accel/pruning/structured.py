from __future__ import annotations

import logging

import torch

from llm_accel.models.gpt import GPTModel

log = logging.getLogger("llm_accel.pruning.structured")


def prune_attention_heads_by_l2_(
    model: GPTModel, *, heads_to_prune_per_layer: int
) -> dict[str, list[int]]:
    """
    Structured-ish pruning for this repo: choose lowest-L2 heads and zero them out.

    Important: this does NOT reduce parameter shapes, so it won't guarantee speedups
    without backend/kernel support. It is still useful for structured sparsity analysis.
    """
    if heads_to_prune_per_layer <= 0:
        return {}

    pruned: dict[str, list[int]] = {}
    for li, blk in enumerate(model.blocks):
        attn = blk.attn
        h = attn.n_heads
        d = attn.head_dim
        if heads_to_prune_per_layer >= h:
            raise ValueError("heads_to_prune_per_layer must be < n_heads")

        # Score heads by L2 norm of the corresponding QKV output rows.
        # qkv weight: [3*d_model, d_model]; rows map to (q,k,v) each [d_model, d_model]
        w = attn.qkv.weight.detach()
        d_model = w.shape[1]
        w_q = w[0:d_model, :]
        w_k = w[d_model : 2 * d_model, :]
        w_v = w[2 * d_model : 3 * d_model, :]

        # For each head, consider its slice in each of q/k/v: rows [head*d:(head+1)*d]
        scores = []
        for hi in range(h):
            sl = slice(hi * d, (hi + 1) * d)
            s = (
                w_q[sl].float().pow(2).sum()
                + w_k[sl].float().pow(2).sum()
                + w_v[sl].float().pow(2).sum()
            )
            scores.append(float(s.item()))

        idx = torch.tensor(scores).argsort().tolist()
        to_prune = idx[:heads_to_prune_per_layer]

        # Zero out the corresponding rows in q/k/v and corresponding columns in proj.
        with torch.no_grad():
            for hi in to_prune:
                sl = slice(hi * d, (hi + 1) * d)
                attn.qkv.weight[0:d_model, :][sl].zero_()
                attn.qkv.weight[d_model : 2 * d_model, :][sl].zero_()
                attn.qkv.weight[2 * d_model : 3 * d_model, :][sl].zero_()
                # proj: [d_model, d_model], input channels correspond to concatenated heads
                attn.proj.weight[:, sl].zero_()

        key = f"layer_{li}"
        pruned[key] = to_prune
        log.info("Pruned heads in %s: %s", key, to_prune)

    return pruned

