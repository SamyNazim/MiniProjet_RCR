"""Tests sans modèle : embeddings et LLM sont remplacés par des doublures."""
import hashlib
import json

from evaluation.evaluate import load_questions
from rag import config
from rag.index import Index, tokenize
from rag.loader import load_passages
from rag.pipeline import UNAVAILABLE, answer


def fake_embed(texts):
    vectors = []
    for text in texts:
        v = [0.01] * 256
        for token in tokenize(text):
            v[int(hashlib.md5(token.encode()).hexdigest(), 16) % 256] += 1
        vectors.append(v)
    return vectors


def fake_llm(draft, verdict=True):
    def llm(system, user, schema=None):
        if "verifications" in system:
            check = {"raison": "test", "prouve": verdict, "utile": verdict}
            return json.dumps({"verifications": [check] * user.count("AFFIRMATION :"),
                               "reponse_complete": True})
        return json.dumps(draft)
    return llm


def make_index(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MIN_SIMILARITY", 0.0)
    return Index(index_dir=tmp_path, embed_fn=fake_embed)


def draft(text, ref="P1.1"):
    return {"statut": "repondu", "affirmations": [{"texte": text, "phrases": [ref]}]}


def test_corpus():
    passages = load_passages(config.CORPUS_DIR)
    assert len(passages) == 39 and len({p.doc_id for p in passages}) == 10
    assert all(s in p.text for p in passages for s in p.sentences)


def test_questions():
    questions = load_questions(config.CORPUS_DIR / "questions_test.csv")
    assert [q["question_id"] for q in questions] == [f"Q{i:02}" for i in range(1, 16)]
    assert questions[13]["type"] == "hors_sujet"


def test_index_is_reused(tmp_path, monkeypatch):
    assert make_index(tmp_path, monkeypatch).rebuilt
    assert not make_index(tmp_path, monkeypatch).rebuilt


def test_linked_exception_is_retrieved(tmp_path, monkeypatch):
    index = make_index(tmp_path, monkeypatch)
    passages, _ = index.search("La bibliothèque est-elle ouverte le samedi 3 octobre 2026 ?")
    ids = {p.id for p in passages}
    assert {"DOC-007#horaires", "DOC-010#modification-temporaire-des-horaires"} <= ids


def test_verification(tmp_path, monkeypatch):
    index = make_index(tmp_path, monkeypatch)
    question = "Combien de documents puis-je emprunter à la bibliothèque ?"
    first = index.search(question)[0][0]
    ok = answer(question, index, fake_llm(draft(first.sentences[0])))
    assert ok.claims and ok.sources[0].excerpts == [first.sentences[0]]
    for bad in (draft("La limite est de 999 documents."), draft("Texte.", "P99.1")):
        assert answer(question, index, fake_llm(bad)).text == UNAVAILABLE
    rejected = answer(question, index, fake_llm(draft(first.sentences[0]), verdict=False))
    assert rejected.text == UNAVAILABLE and not rejected.sources
    assert answer(question, index, lambda *a: "pas du JSON").text == UNAVAILABLE


def test_threshold_skips_llm(tmp_path, monkeypatch):
    index = make_index(tmp_path, monkeypatch)
    monkeypatch.setattr(config, "MIN_SIMILARITY", 1.1)
    assert answer("fusées", index, llm=None).text == UNAVAILABLE


def test_statut_indisponible_corrige(tmp_path, monkeypatch):
    index = make_index(tmp_path, monkeypatch)
    question = "Combien de documents puis-je emprunter à la bibliothèque ?"
    first = index.search(question)[0][0]
    wrong = {**draft(first.sentences[0]), "statut": "indisponible"}
    assert answer(question, index, fake_llm(wrong)).status == "repondu"