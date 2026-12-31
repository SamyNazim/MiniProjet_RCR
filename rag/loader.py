"""Lecture du corpus et découpage : une section « ## » = un passage."""
import csv
import hashlib
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

MONTHS = "janvier février mars avril mai juin juillet août septembre octobre novembre décembre".split()


class CorpusError(Exception):
    pass


@dataclass(frozen=True)
class Passage:
    id: str
    doc_id: str
    title: str
    section: str
    doc_type: str
    version: str
    date: str
    file: str
    url: str
    text: str
    sentences: tuple

    @property
    def indexed_text(self) -> str:
        return f"{self.title} > {self.section}\n{self.text}"


def read_text(path: Path) -> str:
    """Les Markdown fournis sont en UTF-16, les CSV en UTF-8."""
    raw = path.read_bytes()
    encoding = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    return raw.decode(encoding).replace("\r\n", "\n")


def slug(text: str) -> str:
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")


def _check_header(content: str, row: dict) -> None:
    year, month, day = (int(x) for x in row["date_publication"].split("-"))
    day_text = "1er" if day == 1 else str(day)
    expected = f"Version {row['version']} — {day_text} {MONTHS[month - 1]} {year}"
    if expected not in content:
        raise CorpusError(f"{row['fichier']} : en-tête différent de metadata.csv ({expected})")


def load_passages(corpus_dir: Path) -> list[Passage]:
    metadata = corpus_dir / "metadata.csv"
    if not metadata.is_file():
        raise CorpusError(f"Fichier introuvable : {metadata}")
    latest = {}  # une seule version indexée par document : la plus élevée
    for row in csv.DictReader(read_text(metadata).splitlines()):
        key = tuple(int(n) for n in row["version"].split("."))
        if row["document_id"] not in latest or key > latest[row["document_id"]][0]:
            latest[row["document_id"]] = (key, row)

    passages = []
    for _, row in latest.values():
        path = corpus_dir / row["fichier"]
        if not path.is_file():
            raise CorpusError(f"Document déclaré mais absent : {row['fichier']}")
        content = read_text(path)
        _check_header(content, row)
        for block in re.split(r"^## ", content, flags=re.M)[1:]:
            heading, _, body = block.partition("\n")
            body = body.strip()
            if not body:
                continue
            section = heading.strip()
            name = re.sub(r"^Article \d+ — ", "", section)
            passages.append(Passage(
                id=f"{row['document_id']}#{slug(name)}", doc_id=row["document_id"],
                title=row["titre"], section=section, doc_type=row["type"],
                version=row["version"], date=row["date_publication"],
                file=row["fichier"], url=row["source_url"], text=body,
                sentences=tuple(s.strip() for s in re.split(r"(?<=[.!?])\s+", body) if s.strip()),
            ))
    if len({p.id for p in passages}) != len(passages):
        raise CorpusError("Deux passages ont le même identifiant.")
    return passages


def fingerprint(passages: list[Passage], model: str) -> str:
    payload = model + "".join(repr(p) for p in passages)
    return hashlib.sha256(payload.encode()).hexdigest()
