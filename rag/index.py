"""Index Chroma persistant et recherche hybride (dense + BM25)."""
import json
import re
import unicodedata

import chromadb
from chromadb.config import Settings
from rank_bm25 import BM25Okapi

from . import config
from .embeddings import embed
from .loader import CorpusError, fingerprint, load_passages

STOPWORDS = set("a au aux avec ce ces dans de des du elle en est et il je la le les leur mon ma "
                "mes ne ou par pas pour puis que quel quelle qui se si sur un une".split())


def tokenize(text: str) -> list[str]:
    ascii_text = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return [t for t in re.findall(r"[a-z0-9]+", ascii_text) if t not in STOPWORDS]


class Index:
    def __init__(self, corpus_dir=None, index_dir=None, embed_fn=embed, links_file=None):
        self.embed = embed_fn
        passages = load_passages(corpus_dir or config.CORPUS_DIR)
        self.passages = {p.id: p for p in passages}
        self.links = self._load_links(links_file or config.LINKS_FILE)
        self.bm25 = BM25Okapi([tokenize(p.indexed_text) for p in passages])
        self.collection, self.rebuilt = self._open(index_dir or config.INDEX_DIR, passages)

    def _load_links(self, path) -> dict:
        links: dict[str, set] = {}
        for source, targets in json.loads(path.read_text(encoding="utf-8")).items():
            for target in targets:
                if source not in self.passages or target not in self.passages:
                    raise CorpusError(f"Lien vers un passage inconnu : {source} / {target}")
                links.setdefault(source, set()).add(target)
                links.setdefault(target, set()).add(source)
        return links

    def _open(self, index_dir, passages):
        client = chromadb.PersistentClient(path=str(index_dir),
                                           settings=Settings(anonymized_telemetry=False))
        mark = fingerprint(passages, config.EMBED_MODEL)
        collection = client.get_or_create_collection("passages", metadata={"hnsw:space": "cosine"})
        stored = collection.get()
        if (set(stored["ids"]) == set(self.passages)
                and all(m["fingerprint"] == mark for m in stored["metadatas"])):
            return collection, False
        # Les embeddings sont calculés avant de toucher à l'ancien index.
        vectors = self.embed([p.indexed_text for p in passages])
        client.delete_collection("passages")
        collection = client.create_collection("passages", metadata={"hnsw:space": "cosine"})
        collection.add(
            ids=[p.id for p in passages], embeddings=vectors,
            documents=[p.text for p in passages],
            metadatas=[{"doc_id": p.doc_id, "section": p.section, "fingerprint": mark} for p in passages],
        )
        return collection, True

    def search(self, question: str, top_k: int = config.TOP_K):
        """Retourne (passages, meilleure similarité cosinus)."""
        result = self.collection.query(query_embeddings=self.embed([question]),
                                       n_results=min(8, len(self.passages)))
        dense = result["ids"][0]
        best = 1 - result["distances"][0][0]
        scores = self.bm25.get_scores(tokenize(question))
        lexical = [pid for score, pid in sorted(zip(scores, self.passages), reverse=True)[:8] if score > 0]

        fused: dict[str, float] = {}
        for ranking in (dense, lexical):
            for rank, pid in enumerate(ranking):
                fused[pid] = fused.get(pid, 0) + 1 / (60 + rank)
        selected = sorted(fused, key=fused.get, reverse=True)[:top_k]
        for pid in list(selected):
            selected += [x for x in sorted(self.links.get(pid, ())) if x not in selected]
        return [self.passages[pid] for pid in selected], best
