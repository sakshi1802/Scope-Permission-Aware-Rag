import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from app.rbac import resolve_allowed_roles

MAX_CHUNK_CHARS = 1200
CHUNK_OVERLAP_CHARS = 100
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$")


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    doc_title: str
    para: int
    text: str
    allowed_roles: tuple[str, ...]
    embedding_text: str = ""


def _hard_split_sentence(sentence: str) -> list[str]:
    remaining = sentence
    pieces = []
    while len(remaining) > MAX_CHUNK_CHARS:
        split_at = remaining.rfind(" ", 0, MAX_CHUNK_CHARS + 1)
        if split_at <= CHUNK_OVERLAP_CHARS:
            split_at = MAX_CHUNK_CHARS
        piece = remaining[:split_at].strip()
        pieces.append(piece)
        remainder = remaining[split_at:].strip()
        overlap = piece[-CHUNK_OVERLAP_CHARS:].strip()
        remaining = f"{overlap} {remainder}".strip() if remainder else ""
    if remaining:
        pieces.append(remaining)
    return pieces


def split_paragraph(text: str) -> list[str]:
    if len(text) <= MAX_CHUNK_CHARS:
        return [text]

    sentences = []
    for sentence in _SENTENCE_BOUNDARY.split(text):
        sentences.extend(_hard_split_sentence(sentence))

    chunks = []
    current = ""
    for sentence in sentences:
        candidate = f"{current} {sentence}".strip() if current else sentence
        if current and len(candidate) > MAX_CHUNK_CHARS:
            chunks.append(current)
            overlap = current[-CHUNK_OVERLAP_CHARS:].strip()
            candidate = f"{overlap} {sentence}".strip()
            current = (
                candidate
                if len(candidate) <= MAX_CHUNK_CHARS
                else sentence
            )
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def parse_doc(path: Path) -> list[Chunk]:
    raw = path.read_text(encoding="utf-8")
    if not raw.startswith("---"):
        raise ValueError(f"{path.name} is missing frontmatter")
    _, frontmatter, body = raw.split("---", 2)
    meta = yaml.safe_load(frontmatter) or {}

    doc_id = path.stem
    title = meta.get("title") or doc_id
    roles = tuple(resolve_allowed_roles(meta.get("allowed_roles") or []))

    chunks = []
    current_heading = ""
    paragraph_lines = []
    paragraph_number = 0

    def flush_paragraph() -> None:
        nonlocal paragraph_number
        text = "\n".join(paragraph_lines).strip()
        paragraph_lines.clear()
        if not text:
            return

        paragraph_number += 1
        parts = split_paragraph(text)
        for part_number, part in enumerate(parts, start=1):
            chunk_id = f"{doc_id}#p{paragraph_number}"
            if len(parts) > 1:
                chunk_id += f".{part_number}"
            embedding_text = "\n".join(
                value for value in (title, current_heading, part) if value
            )
            chunks.append(
                Chunk(
                    chunk_id,
                    doc_id,
                    title,
                    paragraph_number,
                    text,
                    roles,
                    embedding_text,
                )
            )

    for line in body.splitlines():
        stripped = line.strip()
        if not stripped:
            flush_paragraph()
            continue
        heading = _HEADING.match(stripped)
        if heading:
            flush_paragraph()
            current_heading = heading.group(1).strip()
            continue
        paragraph_lines.append(line)
    flush_paragraph()
    return chunks


def load_chunks(docs_dir: str | Path) -> list[Chunk]:
    paths = sorted(p for p in Path(docs_dir).glob("*.md") if not p.name.startswith("_"))
    if not paths:
        raise FileNotFoundError(f"no docs found in {docs_dir}")
    return [chunk for path in paths for chunk in parse_doc(path)]
