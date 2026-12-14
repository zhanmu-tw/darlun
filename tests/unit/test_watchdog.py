"""RSS watchdog — budget enforcement (spec §2, decision 2026-12-14:
RssAnon ≤ limit hard/abort — the unreclaimable heap is the co-tenant threat;
VmRSS is informational (counts reclaimable file-cache); RssAnon ≤ soft warns)."""

import io
import json
import threading
import time

from darlun.engine.metrics import Metrics
from darlun.engine.watchdog import RSSWatchdog, read_rss_mb

_STATUS = """Name:\tpython
VmPeak:\t12345 kB
VmRSS:\t    {rss} kB
RssAnon:\t    {anon} kB
RssFile:\t    {file} kB
RssShmem:\t    {shmem} kB
VmData:\t    999 kB
"""


def _fake_status(tmp_path, rss, anon, file=300, shmem=50):
    p = tmp_path / "status"
    p.write_text(_STATUS.format(rss=rss * 1024, anon=anon * 1024,
                                file=file * 1024, shmem=shmem * 1024))
    return lambda: read_rss_mb(str(p))


def test_read_rss_mb_parses_keys(tmp_path):
    reader = _fake_status(tmp_path, rss=700, anon=293)
    d = reader()
    assert d == {"vmrss": 700, "rssanon": 293, "rssfile": 300, "rssshmem": 50}


def test_real_proc_self_status():
    d = read_rss_mb()
    assert d["vmrss"] > 0
    assert 0 < d["rssanon"] <= d["vmrss"]


def test_under_limit_is_quiet(tmp_path):
    w = RSSWatchdog(limit_mb=1024, soft_mb=512, reader=_fake_status(tmp_path, 700, 293))
    assert w.check() is None
    assert w.last["vmrss"] == 700
    assert w.violations == []


def test_hard_violation_invokes_handler(tmp_path):
    called = []
    w = RSSWatchdog(limit_mb=1024, reader=_fake_status(tmp_path, 1500, 1500),
                    on_violation=lambda: called.append(1))
    rec = w.check()
    assert rec is not None and rec["kind"] == "hard"
    assert rec["metric"] == "rssanon"
    assert called == [1]
    assert w.violations[0]["rssanon_mb"] == 1500


def test_high_vmrss_low_anon_does_not_abort(tmp_path):
    """Regression for the container restart loop: a big *reclaimable* footprint
    (weight mmap / library pages → high VmRSS) with a small unreclaimable heap
    (low RssAnon) must NOT trip the hard abort. The old VmRSS-keyed watchdog
    killed a healthy engine at load (VmRSS 5705MB, RssAnon 436MB)."""
    w = RSSWatchdog(limit_mb=2048, reader=_fake_status(tmp_path, 5705, 436),
                    on_violation=lambda: (_ for _ in ()).throw(AssertionError("aborted!")))
    assert w.check() is None
    assert w.violations == []


def test_soft_warning_fires_once(tmp_path):
    soft = []
    w = RSSWatchdog(limit_mb=4096, soft_mb=512,
                    reader=_fake_status(tmp_path, 700, 600),
                    on_soft=lambda r: soft.append(r))
    assert w.check() is not None          # first sample warns (anon 600 > 512)
    assert w.check() is None              # …but only once
    assert len(soft) == 1


def test_violation_emits_jsonl(tmp_path):
    s = io.StringIO()
    m = Metrics(stream=s)
    w = RSSWatchdog(limit_mb=1024, metrics=m,
                    reader=_fake_status(tmp_path, 2000, 2000),
                    on_violation=lambda: None)
    w.check()
    line = json.loads(s.getvalue().strip())
    assert line["event"] == "rss_violation"
    assert line["kind"] == "hard"
    assert line["metric"] == "rssanon"


def test_thread_starts_and_stops():
    ticks = []
    w = RSSWatchdog(interval_s=0.01, reader=lambda: ticks.append(1) or {"vmrss": 1, "rssanon": 1})
    w.start()
    time.sleep(0.05)
    w.stop(timeout=2.0)
    n = len(ticks)
    time.sleep(0.05)
    assert len(ticks) == n  # stopped: no further samples
    assert n >= 1


def test_loading_phase_relaxes_hard_limit(tmp_path):
    """Spec §2: ≤2GB transient anon during load; the steady ceiling (limit_mb)
    applies once generation starts. Anon between the two only aborts steady."""
    w = RSSWatchdog(limit_mb=1024, load_limit_mb=2048,
                    reader=_fake_status(tmp_path, 1500, 1500),
                    on_violation=lambda: None)
    w.set_phase("loading")
    assert w.check() is None            # anon 1500 > 1024 but < 2048 → tolerated
    w.set_phase("steady")
    rec = w.check()
    assert rec is not None and rec["kind"] == "hard"
    assert rec["phase"] == "steady"


def test_loading_phase_violation_beyond_load_limit(tmp_path):
    w = RSSWatchdog(limit_mb=1024, load_limit_mb=2048,
                    reader=_fake_status(tmp_path, 2500, 2500),
                    on_violation=lambda: None)
    w.set_phase("loading")
    rec = w.check()
    assert rec is not None and rec["limit_mb"] == 2048


def test_soft_anon_warning_suppressed_during_loading(tmp_path):
    soft = []
    w = RSSWatchdog(limit_mb=4096, soft_mb=512,
                    reader=_fake_status(tmp_path, 700, 600),
                    on_soft=lambda r: soft.append(r))
    w.set_phase("loading")
    assert w.check() is None            # transient buffers don't warn
    w.set_phase("steady")
    assert w.check() is not None        # …but the same sample warns once steady
    assert len(soft) == 1


def test_reader_error_does_not_kill_thread(tmp_path):
    def bad_reader():
        raise OSError("/proc unavailable")
    w = RSSWatchdog(interval_s=0.01, reader=bad_reader)
    w.start()
    time.sleep(0.05)
    w.stop(timeout=2.0)
    assert w._thread is None