"""Единая обёртка над LLM. Провайдер выбирается в .env, код агента от него не зависит.

Поддерживается:
  - любой OpenAI-совместимый сервер: Ollama (локально), OpenRouter, YandexGPT, vLLM и т.д.
  - GigaChat через официальный SDK `gigachat` (pip install gigachat): LLM_PROVIDER=gigachat, GIGACHAT_CREDENTIALS=<ключ>.
  - Claude: LLM_PROVIDER=anthropic + ANTHROPIC_API_KEY (официальный API) или LLM_PROVIDER=claude_cli — через установленный
    Claude Code в неинтерактивном режиме (claude -p) по подписке, без ключа: для экспериментов и бенчмарка.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


@dataclass
class LLMStats:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    api_seconds: float = 0.0  # время ответа самой модели (для claude_cli — без запуска CLI)
    cost_usd: float = 0.0  # по прайсу Anthropic API (для claude_cli — total_cost_usd из ответа CLI)


# Профили: переключение модели одной строкой LLM_PROFILE в .env. Отдельные LLM_* переопределяют значения профиля.
PROFILES = {
    "gigachat": {"provider": "gigachat", "model": "GigaChat-3-Ultra", "reasoning_effort": "",
                 "label": "GigaChat-3-Ultra · облако Сбера"},
    "local": {"provider": "openai_compat", "base_url": "http://localhost:11434/v1", "model": "qwen3.5:9b",
              "reasoning_effort": "none", "label": "Qwen 3.5 9B · локально, данные не покидают сервер"},
    # Claude: с ANTHROPIC_API_KEY — официальный API, без ключа — установленный Claude Code (`claude -p`). Модель и
    # уровень размышлений выбраны замером на бенчмарке (Haiku, Sonnet, Opus на 24 тестовых диалогах); LLM_MODEL /
    # LLM_EFFORT переопределяют.
    "claude": {"provider": "anthropic" if os.getenv("ANTHROPIC_API_KEY") else "claude_cli", "model": "claude-sonnet-5-5",
               "effort": "low", "reasoning_effort": "", "label": "Claude Sonnet 5.5 · облако Anthropic"},
}

# $ за 1 млн токенов (вход, выход), прайс Anthropic API; чтение кэша — 0,1 цены входа, запись — 1,25
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00), "claude-opus-5-5": (4.00, 20.00)}


def _cfg(key: str, default: str) -> str:
    """LLM_<KEY> из окружения, иначе значение профиля LLM_PROFILE, иначе default."""
    env = os.getenv(f"LLM_{key.upper()}")
    if env is not None:
        return env
    return PROFILES.get(os.getenv("LLM_PROFILE", "local"), {}).get(key, default)


@dataclass
class LLM:
    provider: str = field(default_factory=lambda: _cfg("provider", "openai_compat"))
    base_url: str = field(default_factory=lambda: _cfg("base_url", "http://localhost:11434/v1"))
    api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", "ollama"))
    model: str = field(default_factory=lambda: _cfg("model", "qwen3.5:9b"))
    # "none" выключает режим размышлений у Qwen в Ollama (иначе ответ в 15 раз дольше).
    reasoning_effort: str = field(default_factory=lambda: _cfg("reasoning_effort", "none"))
    timeout: float = field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT", "300")))
    # глубина размышлений Claude: low | medium | high (пусто — по умолчанию модели)
    effort: str = field(default_factory=lambda: _cfg("effort", ""))
    stats: LLMStats = field(default_factory=LLMStats)

    def __post_init__(self) -> None:
        self._lock = threading.Lock()  # клиент потокобезопасен, счётчики — нет
        if self.provider == "claude_cli":
            self._client = None
            self._cwd = tempfile.mkdtemp(prefix="claude_cli_")  # пустая папка: без CLAUDE.md и настроек проекта
        elif self.provider == "anthropic":
            import anthropic

            self._client = anthropic.Anthropic(timeout=self.timeout)
        elif self.provider == "gigachat":
            from gigachat import GigaChat

            self._client = GigaChat(
                credentials=os.getenv("GIGACHAT_CREDENTIALS") or self.api_key,
                model=self.model or "GigaChat",
                scope=os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
                verify_ssl_certs=False,
                timeout=self.timeout,
            )
        else:
            from openai import OpenAI

            self._client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout)

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model}"

    @property
    def human_label(self) -> str:
        prof = PROFILES.get(os.getenv("LLM_PROFILE", "local"), {})
        return prof["label"] if prof.get("model") == self.model and prof.get("provider") == self.provider else self.label

    def chat(self, messages: list[dict], temperature: float = 0.0, max_tokens: int = 2000,
             meta: dict | None = None, attempts: int = 4) -> str:
        """Как _chat, но с повтором при временных сбоях облака (лимит запросов, 5xx, таймаут, обрыв соединения)."""
        for k in range(attempts):
            try:
                return self._chat(messages, temperature, max_tokens, meta)
            except Exception as e:  # noqa: BLE001
                text = f"{type(e).__name__} {e}".lower()
                transient = any(w in text for w in ("429", "rate", "too many", "timeout", "timed out", "500", "502", "503",
                                                    "504", "overloaded", "connection", "temporar"))
                if not transient or k == attempts - 1:
                    raise
                time.sleep(2 ** (k + 1))
        raise RuntimeError("unreachable")

    def _chat(self, messages: list[dict], temperature: float = 0.0, max_tokens: int = 2000,
              meta: dict | None = None) -> str:
        """meta (необязательно) накапливает calls / completion_tokens / prompt_tokens этого вызова."""
        t0 = time.time()
        api_sec = None
        if self.provider in ("claude_cli", "anthropic"):
            system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
            convo = [m for m in messages if m["role"] != "system"]
            if self.provider == "anthropic":
                # temperature не передаём: текущие модели Claude её не принимают; размышления адаптивные, их глубина — effort.
                # max_tokens с запасом: размышления входят в лимит ответа
                kw = {"output_config": {"effort": self.effort}} if self.effort else {}
                if system:
                    kw["system"] = system
                resp = self._client.messages.create(model=self.model, messages=convo, max_tokens=max(max_tokens, 16000), **kw)
                if resp.stop_reason == "refusal":
                    raise RuntimeError("claude: отказ модели (refusal)")
                text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
                u = resp.usage
                cr, cw = u.cache_read_input_tokens or 0, u.cache_creation_input_tokens or 0
                pin, pout = PRICES.get(self.model, (0.0, 0.0))
                cost = (u.input_tokens * pin + cr * pin * 0.1 + cw * pin * 1.25 + u.output_tokens * pout) / 1e6
                usage = type("U", (), {"prompt_tokens": u.input_tokens + cr + cw, "completion_tokens": u.output_tokens,
                                       "cost_usd": cost})()
            else:
                text, usage, api_sec = self._claude_cli(system, convo)
        elif self.provider == "gigachat":
            resp = self._client.chat(
                {"messages": messages, "temperature": max(temperature, 0.01), "max_tokens": max_tokens}
            )
            text = resp.choices[0].message.content
            usage = getattr(resp, "usage", None)
        else:
            extra = {"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {}
            resp = self._client.chat.completions.create(
                model=self.model, messages=messages, temperature=temperature, max_tokens=max_tokens, **extra
            )
            text = resp.choices[0].message.content or ""
            usage = resp.usage
        pt = (getattr(usage, "prompt_tokens", 0) or 0) if usage is not None else 0
        ct = (getattr(usage, "completion_tokens", 0) or 0) if usage is not None else 0
        cost = (getattr(usage, "cost_usd", 0.0) or 0.0) if usage is not None else 0.0
        with self._lock:
            self.stats.cost_usd += cost
            self.stats.calls += 1
            self.stats.seconds += time.time() - t0
            self.stats.api_seconds += api_sec if api_sec is not None else time.time() - t0
            self.stats.prompt_tokens += pt
            self.stats.completion_tokens += ct
        if meta is not None:
            meta["calls"] = meta.get("calls", 0) + 1
            meta["prompt_tokens"] = meta.get("prompt_tokens", 0) + pt
            meta["completion_tokens"] = meta.get("completion_tokens", 0) + ct
            meta["cost_usd"] = meta.get("cost_usd", 0.0) + cost
        return text

    def _claude_cli(self, system: str, convo: list[dict]) -> tuple[str, object, float | None]:
        """Один запрос через `claude -p`: свой системный промпт вместо промпта Claude Code, без инструментов и сессий.
        Многоходовый диалог (повтор при битом JSON) передаётся одним текстом."""
        if len(convo) == 1:
            prompt = convo[0]["content"]
        else:
            prompt = "\n\n".join(f"[{'Ассистент' if m['role'] == 'assistant' else 'Пользователь'}]\n{m['content']}" for m in convo)
        cmd = ["claude", "-p", "--model", self.model, "--output-format", "json", "--tools", "",
               "--no-session-persistence", "--system-prompt", system or "Отвечай строго по инструкции.",
               # без MCP-серверов, навыков и пользовательских настроек машины: иначе CLI подмешивает к каждому запросу
               # описания чужих инструментов (замер 29.11: 347 тыс. токенов вместо 600) — запрос должен быть как в API
               "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}', "--disable-slash-commands",
               "--setting-sources", "project"]
        if self.effort:
            cmd += ["--effort", self.effort]  # как output_config.effort в API; без флага CLI берёт свой уровень по умолчанию
        r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=self.timeout, cwd=self._cwd)
        try:
            data = json.loads(r.stdout)
        except ValueError:
            raise RuntimeError(f"claude -p: {r.stderr.strip()[:300] or r.stdout.strip()[:300]}") from None
        if r.returncode != 0 or data.get("is_error"):
            # «You've hit your 5-hour limit» — лимит подписки Claude Code, а не сбой: повтор не поможет
            raise RuntimeError(f"claude -p: {str(data.get('result') or r.stderr)[:300]}")
        u = data.get("usage") or {}
        usage = type("U", (), {"prompt_tokens": u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0)
                               + u.get("cache_creation_input_tokens", 0), "completion_tokens": u.get("output_tokens", 0),
                               "cost_usd": data.get("total_cost_usd") or 0.0})()
        api = data.get("duration_api_ms")
        return data.get("result") or "", usage, (api / 1000 if api else None)

    def chat_json(self, prompt: str, system: str | None = None, retries: int = 1, **kw) -> dict:
        # system должен быть байт-в-байт одинаковым между вызовами: тогда Ollama переиспользует KV-кэш префикса
        """Запрос, ответ которого — JSON. При невалидном JSON один раз просим исправить."""
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        last_err: Exception | None = None
        for _ in range(retries + 1):
            text = self.chat(messages, **kw)
            try:
                return extract_json(text)
            except ValueError as e:
                last_err = e
                messages += [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": "Ответ не является валидным JSON. Верни ТОЛЬКО валидный JSON, без пояснений."},
                ]
        raise ValueError(f"LLM не вернула валидный JSON: {last_err}")


def extract_json(text: str) -> dict:
    """Достаёт первый JSON-объект из ответа модели (модели любят оборачивать его в ```json)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    start = text.find("{")
    if start == -1:
        raise ValueError("в ответе нет JSON-объекта")
    depth, in_str, esc = 0, False, False
    for i, ch in enumerate(text[start:], start):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start : i + 1], strict=False)
                except json.JSONDecodeError as e:
                    raise ValueError(str(e)) from e
    raise ValueError("незакрытый JSON-объект")
