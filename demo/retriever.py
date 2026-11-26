"""Small, dependency-light BM25 retriever over the bundled docs folder.

No embeddings or API keys are needed, so the demo runs fully offline.
Documents are split into sentence-level chunks so answers can cite precise passages.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from rank_bm25 import BM25Okapi

DOCS_DIR = Path(__file__).parent / "docs"
_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by can for from how i if in is it of on or the to what when which with "
    "do does my our we you your this that there".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


@dataclass(frozen=True)
class Chunk:
    source: str
    text: str


def load_chunks(docs_dir: Path = DOCS_DIR) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.glob("*.md")):
        for para in path.read_text(encoding="utf-8").split("\n"):
            para = para.strip()
            if not para or para.startswith("#") or "fictional sample content" in para:
                continue
            chunks.append(Chunk(source=path.name, text=para))
    return chunks


class BM25Retriever:
    def __init__(self, chunks: list[Chunk]):
        if not chunks:
            raise ValueError("No documents to index")
        self.chunks = chunks
        self._bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def search(self, query: str, k: int = 3, min_ratio: float = 0.25) -> list[dict]:
        """Top-k chunks; drops weak matches scoring below ``min_ratio`` of the best hit."""
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(self.chunks)), key=lambda i: (-scores[i], i))
        top = max(scores) if len(scores) else 0.0
        out = []
        for i in ranked[:k]:
            if scores[i] <= 0 or scores[i] < min_ratio * top:
                continue
            out.append({"source": self.chunks[i].source, "text": self.chunks[i].text, "score": round(float(scores[i]), 3)})
        return out


@lru_cache(maxsize=1)
def get_retriever() -> BM25Retriever:
    return BM25Retriever(load_chunks())
