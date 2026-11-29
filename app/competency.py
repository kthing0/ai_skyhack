"""Шкала 1–5 по компетенциям бланка оценки SkyNet. Балл считает код из отметок пунктов чек-листа (модель баллов не ставит):
все пункты компетенции выполнены — 5; каждое активное замечание: критичное −2, некритичное −1; минимум 1.
Пункты «не применимо» не учитываются; если в звонке нет ни одного применимого пункта компетенции — балла нет.
Ответ ментора 28.11: шкала на наш выбор, «до 5 — нормально», главное — чтобы картина и алгоритм работали чётко."""
from __future__ import annotations

from app import storage

PENALTY = {"critical": 2, "minor": 1}


def competencies(checklist: dict) -> dict[str, list[str]]:
    """Компетенция бланка -> пункты чек-листа (по полю skynet_competency)."""
    out: dict[str, list[str]] = {}
    for i in checklist["items"]:
        comp = i.get("skynet_competency")
        if comp and i.get("kind", "check") in ("check", "pair"):
            out.setdefault(comp, []).append(i["id"])
    return out


def call_scores(call: dict, checklist: dict) -> dict[str, dict]:
    """-> {компетенция: {"score": 1..5 | None, "issues": [названия пунктов с замечаниями]}}."""
    active = storage.active_findings(call)
    na = set(call.get("na") or [])
    titles = {i["id"]: i["title"] for i in checklist["items"]}
    out = {}
    for comp, items in competencies(checklist).items():
        applicable = [i for i in items if i not in na]
        if not applicable:
            out[comp] = {"score": None, "issues": []}
            continue
        fs = [f for f in active if f["criterion"] in applicable]
        penalty = sum(PENALTY.get(f["severity"], 1) for f in fs)
        out[comp] = {"score": max(1, 5 - penalty), "issues": sorted({titles.get(f["criterion"], f["criterion"]) for f in fs})}
    return out


def profile(calls: list[dict], checklist_for) -> dict[str, float | None]:
    """Средний балл сотрудника по компетенциям за переданные звонки (обычно последние 5)."""
    acc: dict[str, list[int]] = {}
    for c in calls:
        for comp, v in call_scores(c, checklist_for(c)).items():
            if v["score"] is not None:
                acc.setdefault(comp, []).append(v["score"])
    return {comp: round(sum(v) / len(v), 1) if v else None for comp, v in acc.items()}
