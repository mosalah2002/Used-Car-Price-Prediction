"""Split markdown notes into one chunk per '##' section."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    source: str
    title: str
    text: str


def split_markdown(text: str, source: str, max_words: int = 120) -> list[Chunk]:
    chunks, title, words = [], source, []

    def flush() -> None:
        for start in range(0, len(words), max_words):
            chunks.append(Chunk(source, title, " ".join(words[start : start + max_words])))
        words.clear()

    for line in text.splitlines():
        if line.startswith("## "):
            flush()
            title = line[3:].strip()
        elif not line.startswith("# "):
            words.extend(line.split())
    flush()
    return chunks


def load_folder(folder: Path) -> list[Chunk]:
    chunks = []
    for path in sorted(folder.glob("*.md")):
        chunks.extend(split_markdown(path.read_text(encoding="utf-8"), path.name))
    return chunks
