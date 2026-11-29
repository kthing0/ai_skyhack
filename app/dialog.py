"""Формат диалога: список реплик {"role": "operator" | "client", "text": str}."""
from __future__ import annotations

import json
import re

ROLE_ALIASES = {
    "operator": "operator", "оператор": "operator", "агент": "operator", "сотрудник": "operator",
    "специалист": "operator", "бот": "operator", "agent": "operator",
    "client": "client", "клиент": "client", "абонент": "client", "пользователь": "client",
    "user": "client", "customer": "client",
}
ROLE_TITLES = {"operator": "Оператор", "client": "Клиент"}

_LINE_RE = re.compile(r"^\s*([A-Za-zА-Яа-яЁё]+)\s*[:\-—]\s*(.+)$")


def parse_dialog(raw: str | list) -> list[dict]:
    """Принимает текст 'Оператор: ... / Клиент: ...', JSON-список реплик или уже готовый список."""
    if isinstance(raw, list):
        return [{"role": ROLE_ALIASES.get(str(t["role"]).lower(), t["role"]), "text": t["text"]} for t in raw]
    raw = raw.strip()
    if raw.startswith("["):
        return parse_dialog(json.loads(raw))
    turns: list[dict] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        m = _LINE_RE.match(line)
        role = ROLE_ALIASES.get(m.group(1).lower()) if m else None
        if role:
            turns.append({"role": role, "text": m.group(2).strip()})
        elif turns:  # продолжение предыдущей реплики
            turns[-1]["text"] += " " + line.strip()
    if not turns:
        raise ValueError("Не удалось распознать реплики. Ожидается формат 'Оператор: ...' / 'Клиент: ...'")
    return turns


def format_dialog(turns: list[dict]) -> str:
    return "\n".join(f"{ROLE_TITLES.get(t['role'], t['role'])}: {t['text']}" for t in turns)


def speaker_text(turns: list[dict], role: str) -> str:
    return " ".join(t["text"] for t in turns if t["role"] == role)


def format_numbered(turns: list[dict]) -> str:
    """[1] Оператор: …  — модель ссылается на реплики по номеру, цитаты подставляет код."""
    return "\n".join(f"[{k}] {ROLE_TITLES.get(t['role'], t['role'])}: {t['text']}" for k, t in enumerate(turns, 1))
