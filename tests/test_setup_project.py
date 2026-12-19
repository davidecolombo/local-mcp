"""setup_project.py: only the marked block changes; everything else is preserved."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("setup_project", Path(__file__).resolve().parent.parent / "setup_project.py")
sp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sp)

RULES = "# Preferenze globali\n\n- Usa sempre TZero.\n"


def test_append_is_idempotent_and_remove_restores_original(tmp_path):
    f = tmp_path / "CLAUDE.md"
    f.write_text(RULES, encoding="utf-8")
    assert sp.apply(f).startswith("[~] Appended")
    assert f.read_text().startswith(RULES)
    assert sp.apply(f).startswith("[=]")
    assert sp.remove(f).startswith("[~] Removed")
    assert f.read_text() == RULES


def test_replace_old_block_keeps_text_around_it(tmp_path):
    f = tmp_path / "CLAUDE.md"
    f.write_text(f"PRIMA\n\n{sp.BEGIN}\nvecchio qwen3-coder\n{sp.END}\n\nDOPO\n", encoding="utf-8")
    assert sp.apply(f).startswith("[~] Replaced")
    t = f.read_text()
    assert t.startswith("PRIMA\n\n") and t.endswith("\n\nDOPO\n") and "qwen3" not in t
    sp.remove(f)
    assert f.read_text() == "PRIMA\n\nDOPO\n"


def test_crlf_file_stays_crlf(tmp_path):
    f = tmp_path / "CLAUDE.md"
    f.write_bytes(b"# Regole\r\n\r\n- una\r\n")
    sp.apply(f)
    raw = f.read_bytes()
    assert b"\r\n" in raw and raw.replace(b"\r\n", b"").count(b"\n") == 0
    sp.remove(f)
    assert f.read_bytes() == b"# Regole\r\n\r\n- una\r\n"


def test_creates_missing_dir_and_removes_file_it_created(tmp_path):
    f = tmp_path / "nuova" / "CLAUDE.md"
    assert sp.apply(f).startswith("[+] Created")
    assert sp.remove(f).startswith("[-] Removed")
    assert not f.exists()


def test_remove_without_block_changes_nothing(tmp_path):
    f = tmp_path / "CLAUDE.md"
    f.write_text(RULES, encoding="utf-8")
    assert sp.remove(f).startswith("[=]")
    assert f.read_text() == RULES


def test_main_default_path_is_global_claude_md(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    assert sp.main([]) == 0
    assert (tmp_path / ".claude" / "CLAUDE.md").read_text().count(sp.BEGIN) == 1
