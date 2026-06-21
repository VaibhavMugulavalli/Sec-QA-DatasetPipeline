from __future__ import annotations

from typing import Any

import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from .config import Settings
from .utils import parse_json_like


class LLMConfigurationError(RuntimeError):
    pass


class LLMRequestError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        if not settings.llm_api_key:
            raise LLMConfigurationError(
                "LLM_API_KEY is not set. Add it to .env or the environment before running the pipeline."
            )

    def chat_json(self, system_prompt: str, user_prompt: str, temperature: float) -> Any:
        content = self._chat(system_prompt, user_prompt, temperature)
        return parse_json_like(content)

    @retry(
        retry=retry_if_exception_type((requests.RequestException, LLMRequestError)),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def _chat(self, system_prompt: str, user_prompt: str, temperature: float) -> str:
        url = f"{self.settings.llm_base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.settings.llm_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.settings.llm_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
        }
        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=self.settings.llm_timeout_seconds,
        )
        if response.status_code >= 400:
            raise LLMRequestError(f"LLM request failed: {response.status_code} {response.text[:500]}")
        data = response.json()
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMRequestError(f"Unexpected LLM response shape: {data}") from exc
