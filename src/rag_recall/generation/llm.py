"""Language model backends. Each streams text pieces for a list of chat messages."""

import json
import re
from collections.abc import Iterator, Sequence
from typing import Protocol

import httpx

from rag_recall.config import Settings
from rag_recall.text import content_words, sentences

Message = dict[str, str]


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    name: str

    def stream(self, messages: Sequence[Message]) -> Iterator[str]: ...


def complete(llm: LLM, messages: Sequence[Message]) -> str:
    return "".join(llm.stream(messages)).strip()


class ExtractiveLLM:
    """Offline fallback that quotes the best matching source sentences.

    It reads the same prompt as a real model, so the pipeline can be exercised end to
    end without any model server. It does not reason or paraphrase.
    """

    name = "extractive"
    can_rewrite = False

    def stream(self, messages: Sequence[Message]) -> Iterator[str]:
        prompt = messages[-1]["content"]
        context, _, question = prompt.rpartition("\nQuestion: ")
        terms = set(content_words(question))
        scored: list[tuple[float, int, str, str]] = []
        # Titles contain " > " between headings, so match the quoted attribute explicitly.
        block = r'<source id="(\d+)" title="[^"]*">\n(.*?)\n</source>'
        for number, body in re.findall(block, context, flags=re.DOTALL):
            for sentence in sentences(body.replace("\n", "\n\n")):
                overlap = len(terms & set(content_words(sentence)))
                if overlap:
                    scored.append((overlap, -len(scored), sentence.lstrip("-* "), number))
        best = sorted(scored, reverse=True)[:2]
        if not best:
            yield "I don't know based on the indexed documents."
            return
        yield " ".join(f"{sentence} [{number}]" for _, _, sentence, number in best)


class OllamaLLM:
    def __init__(self, base_url: str, model: str, temperature: float, timeout: float) -> None:
        self.name = f"ollama:{model}"
        self.model = model
        self.temperature = temperature
        self._client = httpx.Client(base_url=base_url, timeout=timeout)

    def stream(self, messages: Sequence[Message]) -> Iterator[str]:
        body = {
            "model": self.model,
            "messages": list(messages),
            "stream": True,
            "options": {"temperature": self.temperature, "num_ctx": 8192},
        }
        try:
            with self._client.stream("POST", "/api/chat", json=body) as response:
                if response.is_error:
                    response.read()
                    raise LLMError(f"ollama returned {response.status_code}: {response.text[:200]}")
                for line in response.iter_lines():
                    if not line:
                        continue
                    event = json.loads(line)
                    if "error" in event:
                        raise LLMError(f"ollama: {event['error']}")
                    yield event.get("message", {}).get("content", "")
        except (httpx.HTTPError, json.JSONDecodeError) as exc:
            raise LLMError(f"cannot reach ollama: {exc}") from exc


class OpenAICompatibleLLM:
    """Any ``/chat/completions`` endpoint: hosted APIs, vLLM, LM Studio and similar."""

    def __init__(
        self, base_url: str, api_key: str, model: str, temperature: float, timeout: float
    ) -> None:
        self.name = f"openai:{model}"
        self.model = model
        self.temperature = temperature
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(base_url=base_url, headers=headers, timeout=timeout)

    def stream(self, messages: Sequence[Message]) -> Iterator[str]:
        body = {
            "model": self.model,
            "messages": list(messages),
            "temperature": self.temperature,
            "stream": True,
        }
        try:
            with self._client.stream("POST", "chat/completions", json=body) as response:
                if response.is_error:
                    response.read()
                    raise LLMError(f"model API returned {response.status_code}")
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    choices = json.loads(data).get("choices") or [{}]
                    yield choices[0].get("delta", {}).get("content") or ""
        except (httpx.HTTPError, json.JSONDecodeError) as exc:
            raise LLMError(f"cannot reach model API: {exc}") from exc


def build_llm(settings: Settings) -> LLM:
    if settings.llm == "extractive":
        return ExtractiveLLM()
    if settings.llm == "ollama":
        return OllamaLLM(
            settings.ollama_url, settings.llm_model, settings.temperature, settings.llm_timeout_s
        )
    return OpenAICompatibleLLM(
        settings.openai_base_url,
        settings.openai_api_key,
        settings.llm_model,
        settings.temperature,
        settings.llm_timeout_s,
    )
