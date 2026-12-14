"""Metrics emitter — JSONL contract (spec §9)."""

import io
import json

from darlun.engine.metrics import Metrics


def test_event_is_one_json_line_with_ts():
    s = io.StringIO()
    m = Metrics(stream=s)
    rec = m.event("run_start", model="flux-schnell", steps=4)
    line = json.loads(s.getvalue().strip())
    assert line["event"] == "run_start"
    assert line["model"] == "flux-schnell"
    assert isinstance(line["ts"], float)
    assert rec == line


def test_generation_event_named():
    s = io.StringIO()
    m = Metrics(stream=s)
    m.generation(time_to_final_image=2.9, host_rss_mb=700)
    line = json.loads(s.getvalue().strip())
    assert line["event"] == "generation"
    assert line["time_to_final_image"] == 2.9


def test_file_append_across_instances(tmp_path):
    p = tmp_path / "metrics.jsonl"
    Metrics(path=str(p)).event("a")
    Metrics(path=str(p)).event("b")  # new instance, same file → append
    lines = [json.loads(x) for x in p.read_text().splitlines()]
    assert [x["event"] for x in lines] == ["a", "b"]


def test_events_buffered_in_memory():
    m = Metrics()
    m.event("x", n=1)
    m.event("y")
    assert len(m.events) == 2
    assert m.events[0]["event"] == "x"


def test_non_json_serializable_values_coerced():
    import pathlib
    s = io.StringIO()
    Metrics(stream=s).event("run", out=pathlib.Path("/tmp/x.png"))
    line = json.loads(s.getvalue().strip())
    assert line["out"] == "/tmp/x.png"