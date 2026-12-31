"""Comparaison LLM seul / RAG.

python -m evaluation.evaluate run      exécute les 15 questions
python -m evaluation.evaluate report   produit le tableau (après notation manuelle)
"""
import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from rag import config
from rag.index import Index
from rag.llm import chat
from rag.loader import read_text
from rag.pipeline import UNAVAILABLE, answer

HERE = Path(__file__).parent
OUT = HERE / "results"
BASELINE_PROMPT = ("Réponds en français à la question d'un étudiant de l'Université X. "
                   "Si tu ne connais pas la réponse, dis-le.")
MANUAL = ["exactitude_llm", "exactitude_rag", "hallucination_llm", "hallucination_rag",
          "refus_llm", "citation_justifie_rag"]


def load_questions(path: Path) -> list[dict]:
    """Lit le CSV fourni (lignes doublement guillemetées, « ; » final) sans le modifier."""
    rows = []
    for line in read_text(path).splitlines():
        if not line.strip():
            continue
        line = line.rstrip().rstrip(";")
        row = next(csv.reader([line]))
        if len(row) == 1:
            row = next(csv.reader([row[0]]))
        if len(row) != 5:
            raise ValueError(f"Ligne illisible : {line}")
        rows.append([value.strip().rstrip(";") for value in row])
    questions = [dict(zip(rows[0], row)) for row in rows[1:]]
    fixes = json.loads((HERE / "corrections.json").read_text(encoding="utf-8"))
    for q in questions:
        q.update(fixes.get(q["question_id"], {}))
    return questions


def citations_valid(result) -> bool:
    """Chaque extrait doit être une sous-chaîne exacte du fichier cité."""
    return bool(result.sources) and all(
        excerpt in read_text(config.CORPUS_DIR / source.file)
        for source in result.sources for excerpt in source.excerpts)


def has_grades(sheet: Path) -> bool:
    """Vrai si la notation n'est pas vide (ou si le fichier n'a plus le format attendu)."""
    with sheet.open(encoding="utf-8-sig", errors="replace", newline="") as handle:
        return any(row.get(column) != "" for row in csv.DictReader(handle, delimiter=";") for column in MANUAL)


def run():
    index = Index()
    records = []
    for q in load_questions(config.CORPUS_DIR / "questions_test.csv"):
        print(q["question_id"], flush=True)
        start = time.perf_counter()
        alone = chat(BASELINE_PROMPT, q["question"])
        middle = time.perf_counter()
        rag = answer(q["question"], index)
        end = time.perf_counter()

        expected = set(filter(None, q["source_attendue"].split("|")))
        off_topic = q["type"] == "hors_sujet"
        cited = {s.passage_id.split("#")[0] for s in rag.sources}
        found = {pid.split("#")[0] for pid in rag.retrieved}
        records.append({
            **q, "reponse_llm": alone.strip(), "temps_llm": round(middle - start, 2),
            "reponse_rag": rag.text, "statut_rag": rag.status, "temps_rag": round(end - middle, 2),
            "similarite": round(rag.similarity, 3), "passages": rag.retrieved,
            "extraits": {s.passage_id: s.excerpts for s in rag.sources},
            "auto_refus_correct": (not rag.claims) == off_topic,
            "auto_sources_recuperees": None if off_topic else expected <= found,
            "auto_sources_citees": None if off_topic else expected <= cited,
            "auto_citations_exactes": citations_valid(rag) if rag.sources else None,
        })

    OUT.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    info = {"date": stamp, "llm": config.LLM_MODEL, "provider": config.LLM_PROVIDER,
            "embeddings": config.EMBED_MODEL}
    (OUT / "results.json").write_text(
        json.dumps({"run": info, "records": records}, ensure_ascii=False, indent=2), encoding="utf-8")
    sheet = OUT / "manual.csv"
    # Garder la dernière notation saisie ; une feuille vide ne doit pas l'écraser.
    if sheet.exists() and has_grades(sheet):
        sheet.replace(OUT / "manual.bak.csv")
    with sheet.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle, delimiter=";")
        writer.writerow(["question_id", "question", "attendu", "reponse_llm", "reponse_rag", "extraits"] + MANUAL)
        for r in records:
            writer.writerow([r["question_id"], r["question"], r["reponse_attendue"], r["reponse_llm"],
                             r["reponse_rag"], json.dumps(r["extraits"], ensure_ascii=False)] + [""] * len(MANUAL))
    print(f"Résultats : {OUT / 'results.json'}\nÀ noter à la main : {sheet}")


def ratio(values) -> str:
    values = [v for v in values if v is not None]
    return f"{sum(values)}/{len(values)}" if values else "sans objet"


def graded(sheet, column, positive) -> str:
    values = [row[column].strip().lower() for row in sheet if row[column].strip()]
    return f"{sum(v == positive for v in values)}/{len(values)}" if values else "non noté"


def report():
    data = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    records = data["records"]
    with (OUT / "manual.csv").open(encoding="utf-8-sig", newline="") as handle:
        sheet = list(csv.DictReader(handle, delimiter=";"))
    lines = [
        "# Comparaison LLM seul / RAG", "", f"Exécution : {data['run']}", "",
        "| Indicateur | Méthode | LLM seul | RAG |", "| --- | --- | --- | --- |",
        f"| Réponses correctes | manuelle | {graded(sheet, 'exactitude_llm', 'correcte')} | {graded(sheet, 'exactitude_rag', 'correcte')} |",
        f"| Réponses avec hallucination (fidélité) | manuelle | {graded(sheet, 'hallucination_llm', 'oui')} | {graded(sheet, 'hallucination_rag', 'oui')} |",
        f"| Refus approprié | manuelle (LLM), auto (RAG) | {graded(sheet, 'refus_llm', 'correct')} | {ratio(r['auto_refus_correct'] for r in records)} |",
        f"| Sources attendues récupérées | auto | sans objet | {ratio(r['auto_sources_recuperees'] for r in records)} |",
        f"| Sources attendues citées | auto | sans objet | {ratio(r['auto_sources_citees'] for r in records)} |",
        f"| Extraits présents dans les fichiers | auto | sans objet | {ratio(r['auto_citations_exactes'] for r in records)} |",
        f"| Extraits justifiant la réponse | manuelle | sans objet | {graded(sheet, 'citation_justifie_rag', 'oui')} |",
        f"| Temps médian (s) | auto | {statistics.median(r['temps_llm'] for r in records)} | {statistics.median(r['temps_rag'] for r in records)} |",
        "", "## Détail", "", "| Question | Attendu | LLM seul | RAG |", "| --- | --- | --- | --- |",
    ]
    cell = lambda text: " ".join(text.split()).replace("|", "/")
    lines += [f"| {r['question_id']} {cell(r['question'])} | {cell(r['reponse_attendue'])} | "
              f"{cell(r['reponse_llm'])} | {cell(r['reponse_rag'])} |" for r in records]
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUT / "report.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "report"])
    {"run": run, "report": report}[parser.parse_args().command]()