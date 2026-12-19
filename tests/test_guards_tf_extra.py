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

    monkeypatch.setattr(s, "_tf_post", fake_post)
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


def test_token_count_uses_tensorfold_tokenizer(monkeypatch):
    monkeypatch.setattr(s, "PROVIDER", "tensorfold")
    monkeypatch.setattr(s, "_tf_post", lambda url, json=None, timeout=None: _Resp({"count": 7}))
    assert s._count_tokens("x" * 300) == 7


def test_token_count_falls_back_when_server_is_down(monkeypatch):
    def down(*a, **k):
        raise s.httpx.ConnectError("down")
    monkeypatch.setattr(s, "PROVIDER", "tensorfold")
    monkeypatch.setattr(s, "_tf_post", down)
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


SR = "<<<<<<< SEARCH\n{}\n=======\n{}\n>>>>>>> REPLACE"


def _sr(path, *pairs):
    return f'«edit path="{path}"»\n' + "\n".join(SR.format(a, b) for a, b in pairs) + "\n«/edit»"


def test_sr_apply_exact_insert_delete():
    orig = {F: "a\nb = 500\nc\n"}
    assert s._sr_changes(_sr(F, ("b = 500", "b = 1000")), orig) == ({F: "a\nb = 1000\nc\n"}, "")
    assert s._sr_changes(_sr(F, ("b = 500", "# note\nb = 500")), orig)[0] == {F: "a\n# note\nb = 500\nc\n"}
    assert s._sr_changes(_sr(F, ("a\nb = 500", "a")), orig)[0] == {F: "a\nc\n"}


def test_sr_trailing_whitespace_tolerated_but_not_ambiguity():
    orig = {F: "x = 1   \ny = 2\nx = 1\n"}
    assert s._sr_changes(_sr(F, ("y = 2", "y = 3")), orig)[0] == {F: "x = 1   \ny = 3\nx = 1\n"}
    changes, err = s._sr_changes(_sr(F, ("x = 1", "x = 9")), orig)
    assert changes is None and "matches 2 places" in err


def test_sr_all_or_nothing_and_allowlist():
    orig = {F: "a\nb\n"}
    changes, err = s._sr_changes(_sr(F, ("a", "A"), ("zzz", "Z")), orig)
    assert changes is None and "not found" in err
    changes, err = s._sr_changes(_sr("C:/other.py", ("a", "A")), orig)
    assert changes is None and "allowlist" in err


def test_sr_multiple_pairs_apply_in_order():
    orig = {F: "foo = 1\nprint(foo)\n"}
    out = s._sr_changes(_sr(F, ("foo = 1", "bar = 1"), ("print(foo)", "print(bar)")), orig)[0]
    assert out == {F: "bar = 1\nprint(bar)\n"}


def test_special_token_guard():
    assert s._check_special_tokens("x = 1\n<|channel>video_file_path=\"a\"\n", "x = 1\n") is not None
    assert s._check_special_tokens("x = 1\n", "x = 1\n") is None
    # a file that already contains the text (e.g. this test suite) may keep it
    assert s._check_special_tokens("s = '<|channel>'\n", "s = '<|channel>'\n") is None


def test_token_counts_are_memoized(monkeypatch):
    calls = []
    def post(url, json=None, timeout=None):
        calls.append(1); return _Resp({"count": 5})
    monkeypatch.setattr(s, "PROVIDER", "tensorfold")
    monkeypatch.setattr(s, "_tf_post", post)
    s._TOKEN_COUNTS.clear()
    assert s._count_tokens("same text") == 5 and s._count_tokens("same text") == 5
    assert len(calls) == 1


def test_size_check_skips_counting_small_texts(monkeypatch):
    monkeypatch.setattr(s, "_count_tokens", lambda t: (_ for _ in ()).throw(AssertionError("counted")))
    assert s._check_input_size("x" * 1000, 4096, "t") is None


def test_sr_channel_token_delimiters_from_real_output():
    # Gemma/TensorFold output, insert-after task: '=' and the REPLACE end came out as <|channel>
    orig = {F: "\t\t<tr>\n\t\t\t<td>Anno</td>\n\t\t\t<td><input NAME=\"ANNO\" /></td>\n\t\t</tr>\n"}
    raw = (f'«edit path="{F}"»\n<<<<<<< SEARCH\n<td>Anno</td>\n<td><input NAME="ANNO" /></td>\n<|channel>=\n'
           '<td>Anno</td>\n<td><input NAME="ANNO" /></td>\n<!-- anno a 4 cifre -->\n<|channel>>>>>>>> REPLACE\n<|channel>/edit»')
    out = s._sr_changes(raw, orig)[0][F]
    assert out == "\t\t<tr>\n\t\t\t<td>Anno</td>\n\t\t\t<td><input NAME=\"ANNO\" /></td>\n\t\t\t<!-- anno a 4 cifre -->\n\t\t</tr>\n"


def test_sr_stray_channel_lines_and_repeated_pairs():
    # "both occurrences": the model repeats one pair (here in a loop) with junk lines between
    orig = {F: "a\n\tX = 1\nb\n\tX = 1\nc\n"}
    one = '<<<<<<< SEARCH\n\tX = 1\n=======\n\tX = 2\n>>>>>>> REPLACE'
    raw = f'«edit path="{F}"»\n{one}\n<|channel>junk\n' + f'<|channel>edit path="{F}"»\n{one}\n' * 4
    assert s._sr_changes(raw, orig)[0] == {F: "a\n\tX = 2\nb\n\tX = 2\nc\n"}


def test_sr_single_pair_on_repeated_text_stays_ambiguous():
    orig = {F: "STATO: annullato\nSTATO_NEW: annullato\n"}
    changes, err = s._sr_changes(_sr(F, ("annullato", "annullato!")), orig)
    assert changes is None and "matches 2 places" in err


def test_sr_restarted_replace_and_malformed_pairs():
    orig = {F: "a\nb\n"}
    raw = (f'«edit path="{F}"»\n<<<<<<< SEARCH\na\n<|channel>=\na\nX\n=======\na\nX\n>>>>>>> REPLACE\n«/edit»')
    assert s._sr_changes(raw, orig)[0] == {F: "a\nX\nb\n"}
    assert s._apply_sr("a\nb\n", "a", "a\n=======\nX")[0] is None


def test_sr_same_file_name_accepted_for_a_single_target():
    orig = {"D:/x/carico.asp": "a\n"}
    assert s._sr_changes(_sr(r"D:\git\carico.asp", ("a", "b")), orig)[0] == {"D:/x/carico.asp": "b\n"}
    two = {"D:/x/carico.asp": "a\n", "D:/x/other.asp": "a\n"}
    assert s._sr_changes(_sr(r"D:\git\carico.asp", ("a", "b")), two)[0] is None


def test_sr_empty_replace_needs_a_removal_word():
    orig = {F: "a\nb\n"}
    raw = _sr(F, ("a", ""))
    assert s._sr_changes(raw, orig, "add a comment")[0] is None
    assert s._sr_changes(raw, orig, "remove the line a")[0] == {F: "b\n"}


def test_sr_channel_right_after_divider_is_noise():
    orig = {F: "a\nb\n"}
    raw = f'«edit path="{F}"»\n<<<<<<< SEARCH\na\n=======\n<|channel>x\na\nNEW\n>>>>>>> REPLACE\n«/edit»'
    assert s._sr_changes(raw, orig, "insert NEW after a")[0] == {F: "a\nNEW\nb\n"}


def test_rename_leftovers():
    ch = {F: "foo = 1\nhas_more = 2\nif foo then\n"}
    assert "3: if foo then" in s._rename_leftovers("Rename the variable foo to has_more everywhere in the file.", ch)
    assert s._rename_leftovers("Change the block size", ch) == ""
    assert s._rename_leftovers("rename foo to has_more", {F: "has_more = 1\n"}) == ""


def test_italian_guard_words():
    assert s._check_shrink("x", "x" * 100, "Elimina la funzione deprecata old_api") is None
    assert s._check_shrink("x", "x" * 100, "rimuovi il blocco morto") is None
    assert s._check_shrink("x", "x" * 100, "aggiungi un commento") is not None
    assert s._RETRIEVAL_RE.search("mostrami il file testualmente")
    assert "2: if foo then" in s._rename_leftovers("Rinomina la variabile foo in has_more in tutto il file.",
                                                   {F: "has_more = 1\nif foo then\n"})


def test_translate_flag_skips_the_model(monkeypatch):
    monkeypatch.setattr(s, "TRANSLATE", False)
    monkeypatch.setattr(s, "_call_model", lambda *a, **k: (_ for _ in ()).throw(AssertionError("called")))
    assert s._normalize_instruction("aggiungi un metodo") == "aggiungi un metodo"


def test_prefilled_reply_without_closer_is_closed_only_when_complete(monkeypatch):
    def run(text, finish):
        def post(url, json=None, timeout=None):
            if url.endswith("/tokenize"):
                return _Resp({"tokens": [1]})
            return _Resp({"choices": [{"text": text, "finish_reason": finish}]})
        monkeypatch.setattr(s, "_tf_post", post)
        monkeypatch.setattr(s, "THINK", False)
        return s._call_tensorfold_impl("m", [{"role": "user", "content": "u"}], "sys", 64, 0, f'«file path="{F}"»\n')
    assert s._parse_file_blocks(run("x = 1\n \n", "stop")) == {F: "x = 1"}
    assert s._parse_file_blocks(run("x = 1\n", "length")) == {}


def _headers_sent(monkeypatch, key):
    """Make one _tf_post through a mock transport and return the request headers."""
    import httpx
    seen = {}

    def handler(request):
        seen.update(request.headers)
        return httpx.Response(200, json={})

    monkeypatch.setattr(s, "TENSORFOLD_API_KEY", key)
    monkeypatch.setattr(s, "_TF_DOWN_UNTIL", 0.0)
    monkeypatch.setattr(s, "_TF_CLIENT", None)
    real = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    s._tf_post("http://x/v1/chat/completions", json={})
    return seen


def test_tf_post_sends_bearer_when_a_key_is_configured(monkeypatch):
    assert _headers_sent(monkeypatch, "k-123")["authorization"] == "Bearer k-123"


def test_tf_post_sends_no_authorization_without_a_key(monkeypatch):
    assert "authorization" not in _headers_sent(monkeypatch, "")
