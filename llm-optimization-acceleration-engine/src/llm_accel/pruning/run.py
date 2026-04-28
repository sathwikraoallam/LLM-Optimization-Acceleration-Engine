from __future__ import annotations

import logging
from pathlib import Path

import torch

from llm_accel.configs.prune import PruneConfig
from llm_accel.configs.train import TrainConfig
from llm_accel.common.device import resolve_device
from llm_accel.common.io import write_json
from llm_accel.common.load import build_model_from_cfg, load_checkpoint_weights
from llm_accel.pruning.magnitude import global_magnitude_prune_
from llm_accel.pruning.structured import prune_attention_heads_by_l2_
from llm_accel.pruning.sparsity import model_sparsity
from llm_accel.pruning.eval import eval_synth_next_token_loss

log = logging.getLogger("llm_accel.pruning")


def run_pruning(cfg: PruneConfig) -> None:
    device = resolve_device(cfg.device)
    ckpt_path = Path(cfg.in_checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # Recover training config for model shape (saved by training/run.py).
    train_dir = ckpt_path.parent.parent
    train_cfg_path = train_dir / "config.json"
    if not train_cfg_path.exists():
        raise FileNotFoundError(f"Missing training config next to checkpoint: {train_cfg_path}")
    train_cfg = TrainConfig.model_validate_json(train_cfg_path.read_text())

    model = build_model_from_cfg(train_cfg.model).to(device)
    _ = load_checkpoint_weights(checkpoint_path=ckpt_path, model=model, map_location=device)

    model.eval()
    before = model_sparsity(model)
    eval_before = eval_synth_next_token_loss(
        model=model,
        steps=10,
        batch_size=8,
        seq_len=min(128, train_cfg.model.max_seq_len),
        vocab_size=train_cfg.model.vocab_size,
        device=device,
        seed=123,
    )

    if cfg.method == "magnitude_unstructured":
        pruned = global_magnitude_prune_(model, amount=cfg.amount)
        log.info("Applied global magnitude pruning: amount=%.3f pruned=%d", cfg.amount, pruned)
    elif cfg.method == "structured_heads":
        pruned_heads = prune_attention_heads_by_l2_(
            model, heads_to_prune_per_layer=cfg.heads_to_prune_per_layer
        )
        pruned = sum(len(v) for v in pruned_heads.values())
        log.info(
            "Applied structured head pruning: heads_to_prune_per_layer=%d total_heads_zeroed=%d",
            cfg.heads_to_prune_per_layer,
            pruned,
        )
    else:
        raise ValueError(f"Unknown pruning method: {cfg.method}")

    after = model_sparsity(model)
    eval_after = eval_synth_next_token_loss(
        model=model,
        steps=10,
        batch_size=8,
        seq_len=min(128, train_cfg.model.max_seq_len),
        vocab_size=train_cfg.model.vocab_size,
        device=device,
        seed=123,
    )
    out_path = Path(cfg.out_checkpoint)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "meta": {"pruned_from": str(ckpt_path), "method": cfg.method, "amount": cfg.amount},
            "model": model.state_dict(),
        },
        out_path,
    )

    report = {
        "in_checkpoint": str(ckpt_path),
        "out_checkpoint": str(out_path),
        "method": cfg.method,
        "amount": cfg.amount,
        "before_global_sparsity": before.global_sparsity,
        "after_global_sparsity": after.global_sparsity,
        "eval_before_loss": eval_before.loss,
        "eval_after_loss": eval_after.loss,
        "before_per_tensor": before.per_tensor,
        "after_per_tensor": after.per_tensor,
        "note": "Unstructured sparsity does not guarantee speedup without sparse kernels / backend support.",
    }
    write_json(out_path.with_suffix(".sparsity.json"), report)
    log.info(
        "Sparsity: before=%.3f after=%.3f (report=%s)",
        before.global_sparsity,
        after.global_sparsity,
        str(out_path.with_suffix(".sparsity.json")),
    )

