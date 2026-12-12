"""Block streaming with a VRAM pin set (DESIGN.md M1 → M2).

Meta-device model construction + per-block materialize → run → free via
forward hooks. Two tiers:

- **pin set**: the first ``pin_blocks`` blocks (computed from a VRAM budget)
  are materialized once and stay resident across every forward — they are
  never evicted, so repeated denoise steps don't re-shuttle them.
- **streamed blocks**: the rest are materialized/evicted per forward via
  pre/post hooks (synchronous; prefetch is the next M2 step).

The bit-identical invariant holds regardless of tiering: the same module code
runs the same ops on the same weights; only tensor placement differs.

Usage::

    with torch.device("meta"):
        model = QwenImageTransformer.from_config_dict(cfg)
    streamer = NaiveBlockStreamer(model, seeker,
                                  stream_prefixes=("transformer_blocks.",),
                                  device="cuda", dtype=torch.bfloat16,
                                  vram_budget_bytes=8 * 2**30)
    out = streamer.model(...)   # pinned blocks stay, the rest stream

Non-checkpoint tensors built at construction (RoPE tables, inv_freq buffers)
are forced to CPU inside the model constructors and are never streamed.
"""

from __future__ import annotations

import logging
from typing import Sequence

import torch
import torch.nn as nn

logger = logging.getLogger("darlun.engine")

META = torch.device("meta")

# VRAM left un-pinned for activations, CUDA context, and other resident models
# (VAE ~0.7 GB, text encoder ~1.2 GB, context ~0.5 GB, activations ~1 GB).
# Conservative by design: pinning too few blocks only costs a little streaming;
# pinning too many causes OOM.
_PIN_HEADROOM_BYTES = 3_500_000_000  # 3.5 GB


def _dtype_bytes(dtype: torch.dtype) -> int:
    return torch.empty(1, dtype=dtype).element_size()


class NaiveBlockStreamer:
    """Streams the top-level blocks of a meta-constructed model through a seeker.

    - ``resident`` tensors (model parameter keys NOT under any streamed prefix
      and present in the seeker) are loaded once at init onto device/dtype
    - ``pin_blocks`` streamed blocks (from ``vram_budget_bytes``) stay resident
      across forwards; the remaining streamed blocks get forward pre/post hooks:
      materialize from the seeker before the block runs, evict back to meta
      right after (VRAM freed immediately; the seeker's RAM cache decides
      disk-vs-RAM refetch)
    - keys missing from the seeker (computed tables/buffers) are left as
      constructed; streamed blocks must contain no buffers
    """

    def __init__(
        self,
        model: nn.Module,
        seeker,
        *,
        stream_prefixes: Sequence[str],
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        vram_budget_bytes: int | None = None,
        fp32_key_suffixes: Sequence[str] = (),
    ):
        self.model = model
        self.seeker = seeker
        self.device = torch.device(device)
        self.dtype = dtype
        self._stream_prefixes = tuple(stream_prefixes)
        # keys whose weights stay fp32 regardless of ``dtype`` (mirrors
        # diffusers' ``_keep_in_fp32_modules`` — e.g. FLUX.3 QK-norms)
        self._fp32_key_suffixes = tuple(fp32_key_suffixes)

        model_keys = [n for n, _ in model.named_parameters()]
        stream_keys = {k for k in model_keys if self._is_streamed(k)}
        resident_keys = [k for k in model_keys if k not in stream_keys and k in seeker]

        # resident (non-block) tensors, alive for the streamer's lifetime
        self._resident: dict[str, torch.Tensor] = {}
        for key in resident_keys:
            self._resident[key] = seeker.get(key, device=self.device, dtype=self._dtype_for(key))
        self._place_resident()

        # ordered blocks (ModuleList order preserved by named_modules)
        blocks = [(n, m) for n, m in model.named_modules() if self._is_block(n)]
        if not blocks:
            raise ValueError(f"no streamed blocks found for prefixes {self._stream_prefixes}")

        # pin set: keep the first N blocks resident across forwards
        first_spec = self._build_spec(blocks[0][0], blocks[0][1])
        block_bytes = sum(p.numel() for _, _, _, p in first_spec) * _dtype_bytes(dtype)
        if vram_budget_bytes and vram_budget_bytes > 0:
            avail = vram_budget_bytes - self.resident_param_bytes() - _PIN_HEADROOM_BYTES
            pin_blocks = max(0, min(len(blocks), int(avail // block_bytes)))
        else:
            pin_blocks = 0
        self.pin_blocks = pin_blocks

        # pinned blocks: materialize once, no hooks (never evicted)
        self._pinned: dict[str, torch.Tensor] = {}
        for name, module in blocks[:pin_blocks]:
            for owner, pname, full_key, _meta in self._build_spec(name, module):
                tensor = seeker.get(full_key, device=self.device, dtype=self._dtype_for(full_key))
                owner._parameters[pname] = nn.Parameter(tensor, requires_grad=False)
                self._pinned[full_key] = tensor

        # streamed blocks: pre/post hooks
        self._specs: dict[int, list[tuple[nn.Module, str, str, nn.Parameter]]] = {}
        for name, module in blocks[pin_blocks:]:
            spec = self._build_spec(name, module)
            self._specs[id(module)] = spec
            module.register_forward_pre_hook(self._pre_hook)
            module.register_forward_hook(self._post_hook)

        logger.info(
            "NaiveBlockStreamer: %d blocks (%d pinned, %d streamed, %.0f MB each), "
            "%d resident tensors (%.1f MB) on %s/%s",
            len(blocks), pin_blocks, len(blocks) - pin_blocks, block_bytes / 1e6,
            len(self._resident), self.resident_param_bytes() / 1e6,
            self.device, self.dtype,
        )

    # -- classification ------------------------------------------------------

    def _dtype_for(self, key: str) -> torch.dtype:
        """dtype for a weight key: fp32 for the fp32-kept suffixes, else ``self.dtype``."""
        if self._fp32_key_suffixes and key.endswith(self._fp32_key_suffixes):
            return torch.float32
        return self.dtype

    def _is_streamed(self, key: str) -> bool:
        return any(key.startswith(p) for p in self._stream_prefixes)

    def _is_block(self, name: str) -> bool:
        """Top-level streamed blocks: name == <some prefix><int> exactly.

        Strict: ``transformer_blocks.0.img_mod.0`` (a Sequential inside a
        block) must NOT match — only the ModuleList entries themselves.
        """
        if not any(name.startswith(p) for p in self._stream_prefixes):
            return False
        for prefix in self._stream_prefixes:
            rest = name[len(prefix):]
            if rest.isdigit():
                return True
        return False

    # -- placement helpers ---------------------------------------------------

    def _place_resident(self) -> None:
        for key, tensor in self._resident.items():
            parts = key.split(".")
            owner = self.model
            for part in parts[:-1]:
                owner = getattr(owner, part)
            owner._parameters[parts[-1]] = nn.Parameter(tensor, requires_grad=False)

    def _build_spec(
        self, block_name: str, module: nn.Module
    ) -> list[tuple[nn.Module, str, str, nn.Parameter]]:
        """Per-block spec: (owner module, param name, seeker key, meta placeholder).

        The meta placeholder is the ORIGINAL meta parameter object — eviction
        re-assigns it back (meta params carry shape/dtype for free).
        """
        if list(module.named_buffers(recurse=True)):
            raise NotImplementedError(
                f"{block_name}: streamed buffers are not supported in M1 "
                "(move them to the resident set or the model root)"
            )
        spec = []
        for rel_name, param in module.named_parameters(recurse=True):
            full_key = f"{block_name}.{rel_name}"
            if not param.is_meta:
                raise ValueError(f"{full_key}: expected meta-device param before streaming")
            parts = rel_name.split(".")
            owner = module
            for part in parts[:-1]:
                owner = getattr(owner, part)
            spec.append((owner, parts[-1], full_key, param))
        if not spec:
            raise ValueError(f"{block_name}: no parameters found")
        return spec

    # -- hooks -----------------------------------------------------------------

    def _pre_hook(self, module, args):
        for owner, pname, full_key, _meta in self._specs[id(module)]:
            tensor = self.seeker.get(full_key, device=self.device, dtype=self._dtype_for(full_key))
            owner._parameters[pname] = nn.Parameter(tensor, requires_grad=False)

    def _post_hook(self, module, args, output):
        for owner, pname, _full_key, meta_param in self._specs[id(module)]:
            owner._parameters[pname] = meta_param

    # -- introspection ----------------------------------------------------------

    def streamed_param_bytes(self) -> int:
        total = 0
        for spec in self._specs.values():
            for _owner, _pname, _full_key, meta in spec:
                total += meta.numel() * meta.element_size()
        return total

    def resident_param_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self._resident.values())

    def pinned_param_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self._pinned.values())

    @property
    def fully_pinned(self) -> bool:
        """True when every block is in the pin set (no streamed blocks), i.e.
        the whole model is VRAM-resident and the seeker's RAM cache is
        redundant."""
        return not self._specs

    def release_resident_refs(self) -> None:
        """Drop the streamer's references to resident tensors (their only
        remaining owners are the module parameters). Lets a caller move the
        module to another device and actually free the VRAM."""
        self._resident.clear()

    def offload_pinned(self) -> None:
        """Move pinned blocks + resident tensors to CPU to free VRAM (e.g. just
        before a full-res VAE decode, after the denoise loop is done). The
        seeker's warm RAM cache makes re-loading cheap."""
        self._move_pinned(torch.device("cpu"))

    def onload_pinned(self) -> None:
        """Move pinned blocks + resident tensors back to the compute device.
        Idempotent: tensors already on ``self.device`` are left alone."""
        self._move_pinned(self.device)

    def _move_pinned(self, device: torch.device) -> None:
        for store in (self._resident, self._pinned):
            for key in list(store):
                t = store[key]
                if t.device == device:
                    continue
                moved = t.to(device=device, dtype=self._dtype_for(key))
                store[key] = moved
                parts = key.split(".")
                owner = self.model
                for part in parts[:-1]:
                    owner = getattr(owner, part)
                owner._parameters[parts[-1]] = nn.Parameter(moved, requires_grad=False)

    def block_keys(self) -> list[str]:
        return [full_key for spec in self._specs.values() for _o, _p, full_key, _m in spec]