"""Appel du LLM : Ollama, ou toute API compatible avec /chat/completions."""
from . import config
from .embeddings import ModelError, post


def chat(system: str, user: str, schema: dict | None = None) -> str:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if config.LLM_PROVIDER == "ollama":
        payload = {"model": config.LLM_MODEL, "messages": messages, "stream": False,
                   "think": False, "options": {"temperature": 0, "num_ctx": 8192}}
        if schema:
            payload["format"] = schema
        return post(f"{config.OLLAMA_URL}/api/chat", payload)["message"]["content"]
    if config.LLM_PROVIDER == "openai":
        if not config.LLM_BASE_URL:
            raise ModelError("LLM_BASE_URL est obligatoire avec LLM_PROVIDER=openai.")
        payload = {"model": config.LLM_MODEL, "messages": messages, "temperature": 0}
        if schema:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {config.LLM_API_KEY}"} if config.LLM_API_KEY else None
        data = post(f"{config.LLM_BASE_URL}/chat/completions", payload, headers)
        return data["choices"][0]["message"]["content"]
    raise ModelError(f"LLM_PROVIDER inconnu : {config.LLM_PROVIDER}")
