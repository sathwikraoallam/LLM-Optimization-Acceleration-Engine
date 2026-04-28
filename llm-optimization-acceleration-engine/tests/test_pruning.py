import pytest

torch = pytest.importorskip("torch")

from llm_accel.models.gpt import GPTConfig, GPTModel
from llm_accel.pruning.magnitude import global_magnitude_prune_
from llm_accel.pruning.structured import prune_attention_heads_by_l2_
from llm_accel.pruning.sparsity import model_sparsity


def test_global_magnitude_prune_increases_sparsity() -> None:
    cfg = GPTConfig(
        vocab_size=64,
        max_seq_len=32,
        n_layers=2,
        n_heads=4,
        d_model=64,
        d_ff=128,
        dropout=0.0,
    )
    m = GPTModel(cfg)
    before = model_sparsity(m).global_sparsity
    pruned = global_magnitude_prune_(m, amount=0.2)
    after = model_sparsity(m).global_sparsity
    assert pruned > 0
    assert after >= before


def test_structured_head_prune_zeros_some_rows() -> None:
    cfg = GPTConfig(
        vocab_size=64,
        max_seq_len=32,
        n_layers=1,
        n_heads=4,
        d_model=64,
        d_ff=128,
        dropout=0.0,
    )
    m = GPTModel(cfg)
    blk = m.blocks[0]
    w_before = blk.attn.qkv.weight.detach().clone()
    pruned = prune_attention_heads_by_l2_(m, heads_to_prune_per_layer=1)
    assert "layer_0" in pruned
    w_after = blk.attn.qkv.weight.detach()
    assert torch.count_nonzero(w_after == 0).item() >= torch.count_nonzero(w_before == 0).item()

