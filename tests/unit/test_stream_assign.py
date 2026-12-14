"""Streaming model assignment — meta init ← safetensors, one tensor at a time
(the hybrid-runtime load path: diffusers model defs, FLASH's RSS discipline)."""

import pytest

pytest.importorskip("torch")
torch = pytest.importorskip("torch")

from safetensors.torch import save_file

from darlun.engine.loader import assign_model_safetensors


class Inner(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 6)
        self.register_buffer("counter", torch.zeros(6))

    def forward(self, x):
        return self.linear(x) + self.counter


class Outer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = Inner()
        self.head = torch.nn.Linear(6, 2)

    def forward(self, x):
        return self.head(self.inner(x))


def _file(tmp_path, state, name="w.safetensors"):
    p = tmp_path / name
    save_file({k: v.contiguous() for k, v in state.items()}, str(p))
    return p


def test_meta_init_then_assign_roundtrips(tmp_path):
    with torch.device("meta"):
        m = Outer()
    assert all(p.is_meta for p in m.parameters())  # zero-cost construction

    ref = Outer()
    p = _file(tmp_path, ref.state_dict())
    rep = assign_model_safetensors(m, p, device="cpu", dtype=torch.float32)

    assert rep.tensors == len(ref.state_dict())
    assert not any(pp.is_meta for pp in m.parameters())
    assert rep.format == "safetensors" and rep.rss_end_mb > 0
    x = torch.randn(2, 4)
    torch.testing.assert_close(m(x), ref(x), atol=1e-6, rtol=1e-6)
    # inference-mode: no gradient tracking on assigned weights
    assert all(not pp.requires_grad for pp in m.parameters())


def test_assign_casts_dtype(tmp_path):
    with torch.device("meta"):
        m = Outer()
    p = _file(tmp_path, Outer().state_dict())
    assign_model_safetensors(m, p, device="cpu", dtype=torch.float16)
    assert all(pp.dtype == torch.float16 for pp in m.parameters())


def test_unknown_source_key_raises(tmp_path):
    with torch.device("meta"):
        m = Outer()
    p = _file(tmp_path, {"nonexistent.weight": torch.randn(2, 2)})
    with pytest.raises(KeyError, match="no slot"):
        assign_model_safetensors(m, p)


def test_partial_coverage_raises_with_names(tmp_path):
    with torch.device("meta"):
        m = Outer()
    p = _file(tmp_path, {"inner.linear.weight": torch.randn(6, 4)})
    with pytest.raises(KeyError, match="missing from checkpoint"):
        assign_model_safetensors(m, p)


def test_assign_onto_real_init_model_works_too(tmp_path):
    """Not only meta models — plain init + assign is the same code path."""
    m = Outer()
    p = _file(tmp_path, Outer().state_dict())
    assign_model_safetensors(m, p, device="cpu")
    assert not any(pp.is_meta for pp in m.parameters())


def test_remap_transforms_checkpoint_keys(tmp_path):
    """Checkpoint naming ≠ definition naming (transformers 5.x flattened
    CLIPTextModel's text_model.* wrapper): remap bridges the gap."""
    with torch.device("meta"):
        m = Outer()
    ref = Outer()
    state = {f"legacy.{k}": v for k, v in ref.state_dict().items()}
    p = _file(tmp_path, state)
    rep = assign_model_safetensors(m, p, device="cpu",
                                   remap=lambda k: k.removeprefix("legacy."))
    assert rep.tensors == len(state)
    x = torch.randn(2, 4)
    torch.testing.assert_close(m(x), ref(x), atol=1e-6, rtol=1e-6)


def test_remap_still_fails_loud_on_genuinely_unknown_key(tmp_path):
    with torch.device("meta"):
        m = Outer()
    state = dict(Outer().state_dict())
    state["bogus.weight"] = torch.randn(2, 2)
    p = _file(tmp_path, state)
    with pytest.raises(KeyError, match="no slot"):
        assign_model_safetensors(m, p, remap=lambda k: k)