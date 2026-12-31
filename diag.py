"""Diagnostic d'une question : python diag.py "Puis-je emprunter 12 livres ?" """
import sys

from rag import config, pipeline
from rag.index import Index
from rag.llm import chat

question = sys.argv[1] if len(sys.argv) > 1 else "Puis-je emprunter 12 livres ?"
appels = []


def espion(system, user, schema=None):
    brut = chat(system, user, schema)
    appels.append(brut)
    print(f"\n--- Réponse brute, appel {len(appels)} ---\n{brut}")
    return brut


print("Question          :", question)
print("Modèle            :", config.LLM_PROVIDER, config.LLM_MODEL)
print("Embeddings        :", config.EMBED_MODEL)
print("Fichier pipeline  :", pipeline.__file__)
print("Correction chargée:", "un livre est un document" in pipeline.ANSWER_PROMPT)

index = Index()
r = pipeline.answer(question, index, llm=espion)

print("\nStatut     :", r.status)
print("Réponse    :", r.text)
print("Message    :", r.note or "(aucun)")
print("Similarité :", round(r.similarity, 3))
print("Appels     :", len(appels))
print("\nPremiers passages transmis :")
for pid in r.retrieved[:3]:
    print(f"- {pid} : {index.passages[pid].text}")