"""GPU golden tests — the M1 exit criterion on real CUDA (owl, GPU1).

Proves the spec's load-bearing claims on hardware, not mocks:
  1. arena = one reservation, exact round-trip through views
  2. streaming load: disk → arena with a small host-RAM delta (spec §5)
  3. PCIe ≈ 0 while computing on resident weights (spec §2, §9)
  4. determinism: fixed seed → bit-identical results (spec §2)

Skipped without CUDA. Run on owl with CUDA_VISIBLE_DEVICES=1.
"""

import time

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.gpu

from darlun.engine.arena import Arena
from darlun.engine.loader import load_safetensors, plan_safetensors
from darlun.engine.watchdog import read_rss_mb


def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA on this host")
    cap = torch.cuda.get_device_capability(0)
    if cap != (8, 6):
        pytest.skip(f"spec targets sm_86 (3090); got {cap}")


def test_arena_single_reservation_roundtrip():
    _require_cuda()
    a = Arena("cuda")
    a.plan("w1", (4096, 4096), torch.float16)   # 32MB
    a.plan("w2", (2048, 2048), torch.float16)   # 8MB
    before = torch.cuda.memory_allocated()
    total = a.allocate()
    after = torch.cuda.memory_allocated()
    assert total >= 40 * 2**20
    # one reservation: the allocator delta is the arena (± slack), not per-tensor churn
    assert 0 < after - before <= total + 4 * 2**20
    src = torch.randn(4096, 4096, dtype=torch.float16, device="cuda")
    a["w1"].copy_(src)
    torch.testing.assert_close(a["w1"], src, atol=0, rtol=0)
    # views live on cuda and alias the reservation
    assert a["w1"].device.type == "cuda"
    assert a["w1"].data_ptr() >= a._flat.data_ptr()


def test_streaming_load_small_host_rss_delta(tmp_path):
    _require_cuda()
    from safetensors.torch import save_file
    tensors = {f"block.{i}.weight": torch.randn(1024, 1024, dtype=torch.float16)
               for i in range(16)}  # 32MB total
    p = tmp_path / "stream.safetensors"
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(p))

    arena = Arena("cuda")
    plan_safetensors(p, arena)
    arena.allocate()
    rss0 = read_rss_mb()["rssanon"]
    rep = load_safetensors(p, arena, device="cuda")
    rss1 = read_rss_mb()["rssanon"]

    assert rep.tensors == 16
    for k, v in tensors.items():
        torch.testing.assert_close(arena[k].cpu(), v, atol=0, rtol=0)
    # spec §2: ≤2GB transient during load — a 32MB stream must not move RSS
    # by more than a small margin (mmap faults + CUDA bookkeeping)
    assert rss1 - rss0 < 300, f"host RSS grew {rss1 - rss0}MB during load"


def _nvml_handle_for_current_cuda():
    """Map torch's CUDA device 0 → its NVML handle.

    With CUDA_VISIBLE_DEVICES=1, NVML index 0 is a *different physical card*
    (the LLM co-tenant's) — sampling it would measure the wrong tenant.
    torch's device `uuid` matches NVML's UUID (minus the "GPU-" prefix);
    measured on owl 2026-12-14: torch.minor (6) ≠ NVML minor (1), so UUID
    is the reliable key, not minor. Returns None when unmappable (the test
    then degrades to the structural guarantee only).
    """
    import pynvml
    pynvml.nvmlInit()
    props = torch.cuda.get_device_properties(0)
    want = str(getattr(props, "uuid", "")).lower()
    if not want:
        return None
    for i in range(pynvml.nvmlDeviceGetCount()):
        h = pynvml.nvmlDeviceGetHandleByIndex(i)
        try:
            uu = pynvml.nvmlDeviceGetUUID(h)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(uu, bytes):
            uu = uu.decode("utf-8", "replace")
        if uu.lower().removeprefix("gpu-") == want:
            return h
    return None


def test_pcie_idle_during_resident_compute():
    _require_cuda()

    # Structural guarantee (the real contract): every tensor in the compute
    # loop is resident; the loop performs no host↔device transfer at all.
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    b = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    assert a.device.type == b.device.type == "cuda"
    for _ in range(5):
        c = a @ b
    torch.cuda.synchronize()
    assert c.device.type == "cuda"

    # NVML measurement on *our* card, when the bus-id mapping works
    try:
        import pynvml
        handle = _nvml_handle_for_current_cuda()
    except ImportError:
        pytest.skip("pynvml not installed")
    if handle is None:
        pytest.skip("cannot map CUDA device → NVML handle (uuid unavailable)")

    tx = pynvml.NVML_PCIE_UTIL_TX_BYTES
    rx = pynvml.NVML_PCIE_UTIL_RX_BYTES
    samples = []
    t_end = time.time() + 1.0
    while time.time() < t_end:
        for _ in range(20):
            c = a @ b
        torch.cuda.synchronize()
        samples.append((pynvml.nvmlDeviceGetPcieThroughput(handle, tx),
                        pynvml.nvmlDeviceGetPcieThroughput(handle, rx)))
    tx_avg = sum(s[0] for s in samples) / len(samples)   # KB/s
    rx_avg = sum(s[1] for s in samples) / len(samples)
    # ~0 bytes/step: allow a tiny baseline for NVML noise/other contexts
    assert tx_avg < 50 * 1024, f"PCIe TX {tx_avg/1024:.1f} MB/s during resident compute"
    assert rx_avg < 50 * 1024, f"PCIe RX {rx_avg/1024:.1f} MB/s during resident compute"


def test_determinism_fixed_seed_bit_identical():
    _require_cuda()
    def sample():
        g = torch.Generator(device="cuda").manual_seed(1234)
        x = torch.randn(64, 64, generator=g, device="cuda", dtype=torch.float16)
        w = torch.randn(64, 64, generator=g, device="cuda", dtype=torch.float16)
        return (x @ w)
    a, b = sample(), sample()
    assert torch.equal(a, b)
    # and CPU-side generator reproducibility (the latent-noise path)
    gc_ = torch.Generator(device="cpu").manual_seed(7)
    c1 = torch.randn(128, 128, generator=gc_, dtype=torch.float16)
    gc_ = torch.Generator(device="cpu").manual_seed(7)
    c2 = torch.randn(128, 128, generator=gc_, dtype=torch.float16)
    assert torch.equal(c1, c2)