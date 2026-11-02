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


def test_loop_detector():
    loop = "git archive -o a.zip -- $(git diff --name-only $base..HEAD | grep big) " * 40
    assert s._looks_looped(loop)
    bullets = "\n".join(f"* **F_{i}**: returns the name and the description of item {i}." for i in range(47))
    assert not s._looks_looped(bullets)
    assert not s._looks_looped("short answer")


def test_snippet_loop_returns_error(monkeypatch):
    monkeypatch.setattr(s, "_call_model", lambda *a, **k: "Get-ChildItem | Compress-Archive -DestinationPath x.zip; " * 50)
    assert "stuck repeating" in s.local_snippet("zip it")


def test_token_count_uses_tensorfold_tokenizer(monkeypatch):
    monkeypatch.setattr(s, "PROVIDER", "tensorfold")
    monkeypatch.setattr(s.httpx, "post", lambda url, json=None, timeout=None: _Resp({"count": 7}))
    assert s._count_tokens("x" * 300) == 7


def test_token_count_falls_back_when_server_is_down(monkeypatch):
    def down(*a, **k):
        raise s.httpx.ConnectError("down")
    monkeypatch.setattr(s, "PROVIDER", "tensorfold")
    monkeypatch.setattr(s.httpx, "post", down)
    assert s._count_tokens("x" * 300) == 100


def test_chunks_fit_a_denser_tokenizer(monkeypatch):
    # 2 chars per token, denser than the 3 chars/token estimate
    monkeypatch.setattr(s, "_count_tokens", lambda t: len(t) // 2)
    text = "".join(f"line {i:05d} xx\n" for i in range(3000))
    chunks = s._chunk_to_fit(text, 1000)
    assert "".join(chunks) == text and all(len(c) // 2 <= 1000 for c in chunks)


def test_read_reserves_room_for_the_reply(monkeypatch, tmp_path):
    f = tmp_path / "f.txt"; f.write_bytes(b"y" * 3000)
    monkeypatch.setattr(s, "NUM_CTX", 2000)
    monkeypatch.setattr(s, "READ_NUM_PREDICT", 600)
    monkeypatch.setattr(s, "_count_tokens", lambda t: len(t) // 3)
    called = {}
    monkeypatch.setattr(s, "_read_mapreduce", lambda fd, ins: called.setdefault("mr", True) and "MR")
    monkeypatch.setattr(s, "_call_model", lambda *a, **k: "single")
    # ~1000 tokens + 512 overhead fit 2000 alone, not with a 600-token reply
    assert s.local_read([str(f)], "summarize this") == "MR"
    monkeypatch.setattr(s, "READ_NUM_PREDICT", 100)
    assert s.local_read([str(f)], "summarize this") == "single"


def test_truncated_read_gets_a_note(monkeypatch, tmp_path):
    f = tmp_path / "f.txt"; f.write_bytes(b"hello\n")
    monkeypatch.setattr(s, "_call_model", lambda *a, **k: s._reply("partial list", True))
    assert "cut off" in s.local_read([str(f)], "list the functions")
    monkeypatch.setattr(s, "_call_model", lambda *a, **k: s._reply("full answer", False))
    assert s.local_read([str(f)], "list the functions") == "full answer"


def test_mapreduce_parts_do_not_speak_for_the_whole_file(monkeypatch):
    prompts = []
    def fake(model, messages, **kw):
        prompts.append(messages[0]["content"]); return s._reply("ok", False)
    monkeypatch.setattr(s, "_call_model", fake)
    monkeypatch.setattr(s, "NUM_CTX", 3000)
    monkeypatch.setattr(s, "_count_tokens", lambda t: len(t) // 3)
    s._read_mapreduce([("big.asp", "".join(f"x = {i}\n" for i in range(3000)))], "what changes in debug?")
    assert len(prompts) > 2
    assert all("not in this part" in p for p in prompts[:-1])
    assert "never let it cancel" in prompts[-1]
