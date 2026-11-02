"""Offline tests for the TensorFold loop guards (kept apart from test_guards.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import server as s

F = "C:/proj/a.py"


def test_repeated_trailing_closers_are_stripped():
    raw = f'<|channel>::file path="{F}"\nbody\n' + "<|channel>:\n" * 40
    assert s._parse_file_blocks(s._tensorfold_clean(raw)) == {F: "body"}


def test_degenerate_detection():
    assert s._tensorfold_degenerate("<|channel>thought\n<|channel>thought\n<|channel>thought\n")
    assert s._tensorfold_degenerate("")
    assert not s._tensorfold_degenerate('<|channel>::file path="x"\nbody')
    assert not s._tensorfold_degenerate("hello")


def test_loop_stops_are_defined():
    assert all("<|channel>" in x or "<channel|>" in x for x in s._TF_LOOP_STOPS)


class _Resp:
    def __init__(self, data):
        self._data = data
        self.text = str(data)

    def raise_for_status(self):
        return self

    def json(self):
        return self._data


def test_prefill_goes_through_completions(monkeypatch):
    calls = []

    def fake_post(url, json=None, timeout=None):
        calls.append((url, json))
        if url.endswith("/tokenize"):
            return _Resp({"tokens": [1, 2, 3] if "messages" in json else [9]})
        return _Resp({"choices": [{"text": "body\n«/file»<turn|>"}]})

    monkeypatch.setattr(s.httpx, "post", fake_post)
    monkeypatch.setattr(s, "THINK", False)
    out = s._call_tensorfold_impl("m", [{"role": "user", "content": "u"}], "sys", 64, 0, f'«file path="{F}"»\n')
    assert s._parse_file_blocks(out) == {F: "body"}
    url, body = calls[-1]
    assert url.endswith("/v1/completions") and body["prompt"] == [1, 2, 3, 9] and body["max_tokens"] == 64


def test_edit_keeps_final_newline_and_unchanged_file_is_noop(monkeypatch, tmp_path):
    a = tmp_path / "a.py"; a.write_bytes(b"A = 1\n")
    b = tmp_path / "b.py"; b.write_bytes(b"B = 1\n")
    reply = f'«file path="{a}"»\nA = 1\n«/file»\n«file path="{b}"»\nB = 2\n«/file»'
    monkeypatch.setattr(s, "_call_model", lambda *args, **kw: reply)
    msg = s.local_edit([str(a), str(b)], "Set B to 2.")
    assert "Modified 1 file" in msg
    assert a.read_bytes() == b"A = 1\n" and b.read_bytes() == b"B = 2\n"
