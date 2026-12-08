"""Deterministic BM25 retrieval over UTF-8 Markdown and text files."""

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from math import fsum, log1p
from pathlib import Path
import re
from textwrap import wrap
from unicodedata import normalize


_WORD = re.compile(r"[^\W_]+")
_BLANK_LINE = re.compile(r"\n[ \t]*\n(?:[ \t]*\n)*")
_HEADING = re.compile(r"#{1,6}[ \t]+[^\n]+")
_COMMON_WORDS = frozenset(
    "a an and are as at be by can could did do does for from had has have how i in "
    "is it me my of on or our should that the their there this to was were what when "
    "where which who will with would you your".split()
)
_CHUNK_WIDTH = 1200


def _tokens(text: str) -> list[str]:
    words = _WORD.findall(normalize("NFKC", text).casefold())
    return [word for word in words if word not in _COMMON_WORDS]


def _passages(text: str) -> Iterator[str]:
    headings: list[str] = []
    for paragraph in _BLANK_LINE.split(text.strip()):
        paragraph = paragraph.strip()
        if _HEADING.fullmatch(paragraph):
            headings.append(paragraph)
            continue
        if not _tokens(paragraph):
            continue
        passage = "\n\n".join([*headings, paragraph])
        headings.clear()
        if len(passage) <= _CHUNK_WIDTH:
            yield passage
        else:
            yield from wrap(passage, width=_CHUNK_WIDTH)


@dataclass(frozen=True)
class SearchHit:
    citation_id: str
    source: str
    text: str
    score: float


@dataclass(frozen=True)
class _Chunk:
    citation_id: str
    source: str
    text: str
    terms: Counter[str]
    length: int


class SearchIndex:
    """Index paragraphs locally and rank matches by BM25 relevance."""

    def __init__(self, chunks: list[_Chunk]):
        self._chunks = tuple(chunks)
        self._document_count = len({chunk.source for chunk in chunks})
        self._average_length = (
            sum(chunk.length for chunk in chunks) / len(chunks) if chunks else 0.0
        )
        frequencies: Counter[str] = Counter()
        for chunk in chunks:
            frequencies.update(chunk.terms.keys())
        count = len(chunks)
        self._idf = {
            term: log1p((count - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in frequencies.items()
        }

    @classmethod
    def from_directory(cls, directory: Path) -> "SearchIndex":
        if not directory.is_dir():
            raise NotADirectoryError(f"Corpus directory does not exist: {directory}")

        chunks: list[_Chunk] = []
        for path in sorted(directory.rglob("*"), key=lambda path: path.as_posix()):
            if path.suffix.lower() not in {".md", ".txt"}:
                continue
            if path.is_symlink() or not path.is_file():
                continue
            source = path.relative_to(directory).as_posix()
            passages = _passages(path.read_text(encoding="utf-8-sig"))
            for number, passage in enumerate(passages, start=1):
                terms = Counter(_tokens(passage))
                if terms:
                    chunks.append(_Chunk(
                        citation_id=f"{source}#{number}",
                        source=source,
                        text=passage,
                        terms=terms,
                        length=sum(terms.values()),
                    ))
        return cls(chunks)

    @property
    def document_count(self) -> int:
        return self._document_count

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def search(self, query: str, limit: int = 3) -> list[SearchHit]:
        if limit < 1:
            raise ValueError("limit must be at least 1")

        query_terms = [term for term in dict.fromkeys(_tokens(query)) if term in self._idf]
        if not query_terms:
            return []

        k1, b = 1.2, 0.75
        ranked: list[tuple[float, int]] = []
        for order, chunk in enumerate(self._chunks):
            length_adjustment = k1 * (1 - b + b * chunk.length / self._average_length)
            weights: list[float] = []
            for term in query_terms:
                frequency = chunk.terms[term]
                if frequency:
                    weights.append(
                        self._idf[term] * frequency * (k1 + 1) / (frequency + length_adjustment)
                    )
            if weights:
                ranked.append((-fsum(weights), order))

        hits = []
        for negative_score, order in sorted(ranked)[:limit]:
            chunk = self._chunks[order]
            hits.append(SearchHit(chunk.citation_id, chunk.source, chunk.text, -negative_score))
        return hits
