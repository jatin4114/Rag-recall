import pytest

from rag_recall.ingest.loaders import UnsupportedFileError, clean, iter_files, load_bytes


def test_markdown_title_comes_from_first_heading():
    doc = load_bytes("a.md", b"# Travel Policy\r\n\r\nBook early.")
    assert doc.title == "Travel Policy"
    assert doc.text == "# Travel Policy\n\nBook early."


def test_html_drops_scripts_and_keeps_headings():
    html = b"<html><script>x()</script><h2>Refunds</h2><p>Within 30 days.</p></html>"
    doc = load_bytes("refund-faq.html", html)
    assert "## Refunds" in doc.text and "Within 30 days." in doc.text
    assert "x()" not in doc.text
    assert doc.title == "Refund Faq"


def test_clean_rejoins_hyphenated_words():
    assert clean("infor-\nmation   here") == "information here"


def test_unknown_type_is_rejected():
    with pytest.raises(UnsupportedFileError):
        load_bytes("x.exe", b"")


def test_iter_files_skips_hidden_and_unsupported(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "a.md").write_text("no")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("yes")
    (tmp_path / "c.bin").write_text("no")
    assert [source for _, source in iter_files(tmp_path)] == ["sub/b.txt"]
