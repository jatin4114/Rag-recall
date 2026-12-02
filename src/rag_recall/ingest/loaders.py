"""File loaders. Each returns plain text with markdown-style ``#`` headings preserved."""

import io
import re
from collections.abc import Callable, Iterator
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader

from rag_recall.models import Document


class UnsupportedFileError(ValueError):
    pass


def _decode(data: bytes) -> str:
    return data.decode("utf-8-sig", errors="replace")


def _html(data: bytes) -> str:
    soup = BeautifulSoup(_decode(data), "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "noscript"]):
        tag.decompose()
    for level in range(1, 7):
        for tag in soup.find_all(f"h{level}"):
            tag.replace_with(f"\n\n{'#' * level} {tag.get_text(' ', strip=True)}\n\n")
    for tag in soup.find_all(["p", "li", "tr", "br", "div"]):
        tag.append("\n")
    return soup.get_text()


def _pdf(data: bytes) -> str:
    reader = PdfReader(io.BytesIO(data))
    return "\n\n".join(page.extract_text() or "" for page in reader.pages)


LOADERS: dict[str, Callable[[bytes], str]] = {
    ".md": _decode,
    ".markdown": _decode,
    ".txt": _decode,
    ".html": _html,
    ".htm": _html,
    ".pdf": _pdf,
}


def clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # re-join words hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _title(text: str, fallback: str) -> str:
    match = re.search(r"^# (.+)$", text, flags=re.MULTILINE)
    return match.group(1).strip() if match else fallback


def load_bytes(name: str, data: bytes, source: str | None = None) -> Document:
    suffix = Path(name).suffix.lower()
    loader = LOADERS.get(suffix)
    if loader is None:
        raise UnsupportedFileError(f"unsupported file type: {suffix or name}")
    text = clean(loader(data))
    fallback = Path(name).stem.replace("-", " ").replace("_", " ").title()
    return Document(
        source=source or name,
        title=_title(text, fallback),
        text=text,
        metadata={"type": suffix.lstrip(".")},
    )


def iter_files(path: Path) -> Iterator[tuple[Path, str]]:
    """Yield ``(file, source_id)`` for every supported file under ``path``."""
    if path.is_file():
        yield path, path.name
        return
    if not path.is_dir():
        raise FileNotFoundError(path)
    for file in sorted(path.rglob("*")):
        relative = file.relative_to(path)
        hidden = any(part.startswith(".") for part in relative.parts)
        if file.is_file() and file.suffix.lower() in LOADERS and not hidden:
            yield file, relative.as_posix()
