from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
import torch.nn.functional as F

from llm_accel.configs.train import TrainConfig
from llm_accel.models.gpt import GPTConfig, GPTModel
from llm_accel.training.checkpointing import save_checkpoint
from llm_accel.training.metrics import StepMetrics, ThroughputMeter, cuda_peak_memory_mb
from llm_accel.training.synth_data import make_synth_batch

log = logging.getLogger("llm_accel.training")


def _amp_dtype(cfg: TrainConfig) -> torch.dtype:
    if cfg.amp.dtype == "bf16":
        return torch.bfloat16
    return torch.float16


def _device(cfg: TrainConfig) -> torch.device:
    if cfg.device == "cuda" and not torch.cuda.is_available():
        log.warning("CUDA not available; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(cfg.device)


def _write_jsonl(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")


def run_training(cfg: TrainConfig) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg.to_yaml_dict(), indent=2, default=str))

    device = _device(cfg)
    torch.manual_seed(cfg.data.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.data.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    model_cfg = GPTConfig(
        vocab_size=cfg.model.vocab_size,
        max_seq_len=cfg.model.max_seq_len,
        n_layers=cfg.model.n_layers,
        n_heads=cfg.model.n_heads,
        d_model=cfg.model.d_model,
        d_ff=cfg.model.d_ff,
        dropout=cfg.model.dropout,
    )
    model = GPTModel(model_cfg).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.optim.lr,
        betas=cfg.optim.betas,
        eps=cfg.optim.eps,
        weight_decay=cfg.optim.weight_decay,
    )

    use_amp = cfg.amp.enabled and device.type == "cuda"
    amp_dtype = _amp_dtype(cfg)
    scaler: torch.cuda.amp.GradScaler | None
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp and amp_dtype == torch.float16)

    model.train()

    gen = torch.Generator(device=device)
    gen.manual_seed(cfg.data.seed)

    meter = ThroughputMeter()
    metrics_path = out_dir / "metrics.jsonl"

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    tokens_seen = 0
    optimizer.zero_grad(set_to_none=True)

    for step in range(1, cfg.data.steps + 1):
        # gradient accumulation
        loss_accum = 0.0
        micro_tokens = 0

        for _micro in range(cfg.grad_accum_steps):
            batch = make_synth_batch(
                batch_size=cfg.data.batch_size,
                seq_len=cfg.data.seq_len,
                vocab_size=cfg.model.vocab_size,
                device=device,
                generator=gen,
            )
            micro_tokens += int(batch.input_ids.numel())

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(batch.input_ids)
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    batch.labels.view(-1),
                    reduction="mean",
                )
                loss = loss / cfg.grad_accum_steps

            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            loss_accum += float(loss.detach().item())

        if cfg.clip_grad_norm is not None:
            if scaler is not None and scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.clip_grad_norm)

        if scaler is not None and scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        tokens_seen += micro_tokens
        meter.add_tokens(micro_tokens)

        if step % cfg.log_every == 0 or step == 1:
            if device.type == "cuda":
                torch.cuda.synchronize()
            tps = meter.tokens_per_sec()
            peak_alloc, peak_rsv = cuda_peak_memory_mb()
            lr = float(optimizer.param_groups[0]["lr"])

            sm = StepMetrics(
                step=step,
                loss=loss_accum,
                tokens_per_sec=tps,
                peak_allocated_mb=peak_alloc,
                peak_reserved_mb=peak_rsv,
                lr=lr,
            )
            log.info(
                "step=%d loss=%.4f tok/s=%.1f peak_alloc=%.1fMB peak_rsv=%.1fMB",
                sm.step,
                sm.loss,
                sm.tokens_per_sec,
                sm.peak_allocated_mb or -1.0,
                sm.peak_reserved_mb or -1.0,
            )
            _write_jsonl(metrics_path, sm.__dict__)
            meter.reset()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()

        if step % cfg.save_every == 0 or step == cfg.data.steps:
            from llm_accel.configs.train import CheckpointMeta

            save_checkpoint(
                out_dir=out_dir,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                meta=CheckpointMeta(step=step, tokens_seen=tokens_seen),
            )

