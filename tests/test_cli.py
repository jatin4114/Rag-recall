import json

import pytest
from typer.testing import CliRunner

from rag_recall.cli import app

runner = CliRunner()


@pytest.fixture(autouse=True)
def offline(tmp_path, monkeypatch):
    for key, value in {
        "RAG_DATA_DIR": str(tmp_path / "var"),
        "RAG_EMBEDDER": "hashing",
        "RAG_RERANKER": "lexical",
        "RAG_LLM": "extractive",
    }.items():
        monkeypatch.setenv(key, value)
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "leave.md").write_text("# Leave\nEmployees receive 24 days of annual leave.")
    assert runner.invoke(app, ["ingest", str(docs)]).exit_code == 0


def test_ask_json_and_list():
    result = runner.invoke(app, ["ask", "annual leave days", "--json"])
    assert "24 days" in json.loads(result.stdout)["text"]
    assert "leave.md" in runner.invoke(app, ["list"]).stdout


def test_ask_prints_sources():
    out = runner.invoke(app, ["ask", "annual leave days"]).stdout
    assert "24 days" in out and "[1] Leave (leave.md)" in out


def test_delete_and_reset():
    assert runner.invoke(app, ["delete", "nope.md"]).exit_code == 1
    assert runner.invoke(app, ["delete", "leave.md"]).exit_code == 0
    assert runner.invoke(app, ["reset", "--yes"]).exit_code == 0


def test_public_bind_requires_api_key():
    result = runner.invoke(app, ["serve", "--host", "0.0.0.0"])
    assert result.exit_code == 1 and "RAG_API_KEY" in result.stdout
