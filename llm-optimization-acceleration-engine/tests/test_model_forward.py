import pytest

torch = pytest.importorskip("torch")

from llm_accel.models.gpt import GPTConfig, GPTModel


def test_gpt_forward_shapes() -> None:
    cfg = GPTConfig(
        vocab_size=128,
        max_seq_len=64,
        n_layers=2,
        n_heads=4,
        d_model=64,
        d_ff=256,
        dropout=0.0,
    )
    m = GPTModel(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16), dtype=torch.long)
    y = m(x)
    assert y.shape == (2, 16, cfg.vocab_size)

