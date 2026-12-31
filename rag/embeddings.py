"""Embeddings calculés par Ollama."""
import requests

from . import config


class ModelError(Exception):
    """Service de modèle injoignable ou réponse inutilisable."""


def post(url: str, payload: dict, headers: dict | None = None) -> dict:
    try:
        response = requests.post(url, json=payload, headers=headers, timeout=300)
        response.raise_for_status()
        return response.json()
    except requests.ConnectionError as exc:
        raise ModelError(f"Service injoignable : {url}. Ollama est-il démarré ?") from exc
    except (requests.RequestException, ValueError) as exc:
        detail = getattr(getattr(exc, "response", None), "text", "") or str(exc)
        raise ModelError(f"Erreur du service de modèle : {detail[:300]}") from exc


def embed(texts: list[str]) -> list[list[float]]:
    data = post(f"{config.OLLAMA_URL}/api/embed", {"model": config.EMBED_MODEL, "input": texts})
    return data["embeddings"]
