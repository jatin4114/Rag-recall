"""Command line interface."""

import json
import logging
import sys
import tempfile
import uuid
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from rag_recall.config import Settings
from rag_recall.generation.llm import LLMError
from rag_recall.service import RagService
from rag_recall.store import EmbeddingMismatchError, Store

app = typer.Typer(help="Rag-recall: ask questions about your documents.", no_args_is_help=True)
console = Console()


def _service() -> RagService:
    return RagService.create()


def _fail(error: Exception) -> typer.Exit:
    console.print(f"[red]error:[/red] {escape(str(error))}")
    return typer.Exit(1)


def _stream_answer(service: RagService, question: str, session: str | None) -> dict:
    final: dict = {}
    for event in service.ask_stream(question, session):
        if event["type"] == "token":
            console.out(event["text"], end="")
        elif event["type"] == "done":
            final = event["answer"]
    console.out("")
    for source in final["sources"]:
        marker = "*" if source["number"] in final["cited"] else " "
        where = " > ".join(p for p in (source["title"], source["heading"]) if p)
        label = escape(f"[{source['number']}]")
        console.print(f"[dim]{marker} {label} {escape(where)} ({escape(source['source'])})[/dim]")
    console.print(
        f"[dim]grounded {final['groundedness']:.0%} | {final['timings_ms']['total']:.0f} ms"
        f"{' | cached' if final['cached'] else ''}[/dim]"
    )
    return final


@app.command()
def ingest(
    path: Path = typer.Argument(..., exists=True, help="File or directory to index."),
    prune: bool = typer.Option(False, help="Remove indexed documents missing from PATH."),
) -> None:
    """Index documents (unchanged files are skipped)."""
    try:
        report = _service().indexer.add_path(path, prune=prune)
    except (EmbeddingMismatchError, RuntimeError, ValueError) as exc:
        raise _fail(exc) from exc
    console.print(
        f"added {len(report.added)}, updated {len(report.updated)}, "
        f"skipped {len(report.skipped)}, removed {len(report.removed)}, "
        f"new chunks {report.chunks}"
    )
    for source, reason in report.failed.items():
        console.print(f"[yellow]failed[/yellow] {escape(source)}: {escape(reason)}")
    if report.failed:
        raise typer.Exit(1)


@app.command()
def ask(
    question: str,
    session: str = typer.Option(None, help="Session id for follow-up questions."),
    as_json: bool = typer.Option(False, "--json", help="Print the full result as JSON."),
) -> None:
    """Answer one question."""
    try:
        service = _service()
        if as_json:
            sys.stdout.write(json.dumps(service.ask(question, session).to_dict(), indent=2) + "\n")
        else:
            _stream_answer(service, question, session)
    except (EmbeddingMismatchError, LLMError, RuntimeError) as exc:
        raise _fail(exc) from exc


@app.command()
def chat() -> None:
    """Interactive session with conversation memory. Empty line or Ctrl+C exits."""
    service = _service()
    session = uuid.uuid4().hex
    while True:
        try:
            question = console.input("[bold cyan]> [/bold cyan]").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            break
        try:
            _stream_answer(service, question, session)
        except (EmbeddingMismatchError, LLMError) as exc:
            console.print(f"[red]error:[/red] {escape(str(exc))}")


@app.command("list")
def list_documents() -> None:
    """Show indexed documents."""
    table = Table("source", "title", "chunks", "updated (UTC)")
    for entry in Store(Settings().db_path).documents():
        table.add_row(entry["source"], entry["title"], str(entry["chunks"]), entry["updated_at"])
    console.print(table)


@app.command()
def delete(source: str) -> None:
    """Remove one document from the index."""
    if not Store(Settings().db_path).delete_document(source):
        raise _fail(ValueError(f"not indexed: {source}"))
    console.print(f"deleted {escape(source)}")


@app.command()
def reset(yes: bool = typer.Option(False, "--yes", help="Skip the confirmation.")) -> None:
    """Delete every indexed document."""
    if not yes:
        typer.confirm("Delete the whole index?", abort=True)
    Store(Settings().db_path).reset()
    console.print("index cleared")


@app.command("eval")
def evaluate(
    cases: Path = typer.Argument(Path("data/eval/golden.jsonl"), exists=True),
    corpus: Path = typer.Option(Path("data/corpus"), exists=True, help="Documents to index."),
    answers: bool = typer.Option(False, help="Also generate and grade answers."),
    output: Path = typer.Option(None, help="Write the JSON report here."),
    min_recall: float = typer.Option(0.0, help="Fail if the best config's recall is lower."),
) -> None:
    """Evaluate retrieval (and optionally answers) in a throwaway index."""
    from rag_recall.evaluation import runner

    with tempfile.TemporaryDirectory() as scratch:
        settings = Settings().model_copy(update={"data_dir": Path(scratch)})
        service = RagService.create(settings)
        try:
            service.indexer.add_path(corpus)
            loaded = runner.load_cases(cases)
            rows = runner.evaluate_retrieval(service, loaded)
            console.out(runner.markdown_table(rows))
            report: dict = {"embedder": service.embedder.name, "retrieval": rows}
            if answers:
                report["answers"] = runner.evaluate_answers(service, loaded)
                console.out(json.dumps(report["answers"], indent=2))
        except (LLMError, RuntimeError, ValueError) as exc:
            raise _fail(exc) from exc
        finally:
            service.close()
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    recall = rows[-1][f"recall@{settings.top_k}"]
    if recall < min_recall:
        raise _fail(ValueError(f"recall {recall} is below the required {min_recall}"))


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Run the HTTP API and web UI."""
    settings = Settings()
    if host not in ("127.0.0.1", "localhost", "::1") and not settings.api_key:
        raise _fail(ValueError("set RAG_API_KEY before listening on a non-local address"))
    import uvicorn

    from rag_recall.api.app import create_app

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    uvicorn.run(create_app(settings), host=host, port=port)


if __name__ == "__main__":
    app()
