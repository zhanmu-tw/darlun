"""DARLUN metrics — JSONL observability (spec §9).

Every run emits JSON lines. The headline line (event="generation") carries:
time_to_first_pixel, time_to_final_image, host_rss_mb, pcie_mb_per_step —
plus the phase breakdown (encode/denoise/decode/overhead) and per-step times.

The emitter is deliberately tiny: one dict in, one JSON line out. Anything
smarter (aggregation, dashboards) reads the file afterwards.
"""

from __future__ import annotations

import json
import time
from typing import TextIO


class Metrics:
    """Append-only JSONL emitter.

    ``path``  — file to append to (created on first write)
    ``stream``— already-open writable (used by tests; ignored if path given)
    Neither   — events are buffered in memory only (``.events``), for the
                CLI's end-of-run summary.
    """

    def __init__(self, path: str | None = None, stream: TextIO | None = None):
        self.path = path
        self._stream = stream
        self.events: list[dict] = []

    def event(self, name: str, **fields) -> dict:
        rec = {"ts": round(time.time(), 6), "event": name, **fields}
        self.events.append(rec)
        line = json.dumps(rec, default=str, separators=(",", ":"))
        if self.path:
            with open(self.path, "a") as fh:
                fh.write(line + "\n")
        elif self._stream is not None:
            self._stream.write(line + "\n")
            self._stream.flush()
        return rec

    def generation(self, **fields) -> dict:
        """The headline benchmark line (spec §9)."""
        return self.event("generation", **fields)