"""Метрика эффекта для руководителя: время проверки «слушать целиком» против «по меткам агента».

Измеряется на реально разобранных звонках (длительности и таймкоды замечаний из data/calls), а не задаётся вручную.
Модель затрат руководителя на звонок с замечаниями (параметры вынесены и подписаны на слайде):
  • каждое активное замечание с таймкодом: длина интервала + CONTEXT_SEC контекста + DECIDE_SEC на решение;
  • у пары «вопрос → ответ» дополнительно ANSWER_SEC — прослушать ответ;
  • замечание без таймкода («не выяснил потребности» за весь звонок): READ_SEC — прочитать и решить;
  • зелёный звонок: 0 с — туда «не нужно лезть».
"""
from __future__ import annotations

CONTEXT_SEC, DECIDE_SEC, ANSWER_SEC, READ_SEC = 4.0, 10.0, 8.0, 10.0
SAMPLE_PER_EMPLOYEE = 5  # руководитель сейчас слушает ~5 случайных звонков сотрудника (ментор, 27.11)
ACTIVE = {"pending", "confirmed", "edited"}


def review_seconds(call: dict) -> float:
    if call.get("color") == "green":
        return 0.0
    sec = 0.0
    for f in call.get("findings", []):
        if f.get("status") not in ACTIVE:
            continue
        if f.get("t_start") is not None:
            sec += max(0.0, (f.get("t_end") or f["t_start"]) - f["t_start"]) + CONTEXT_SEC + DECIDE_SEC
            if f.get("linked_t") is not None:
                sec += ANSWER_SEC
        else:
            sec += READ_SEC
    return sec


def compute(calls: list[dict]) -> dict:
    audio = [c for c in calls if c.get("duration")]
    if not audio:
        return {}
    full = sum(c["duration"] for c in audio)
    marks = sum(review_seconds(c) for c in audio)
    green = sum(c.get("color") == "green" for c in audio)
    employees = len({c.get("employee") for c in audio})
    # текущая практика (со слов ментора): 5 случайных звонков на сотрудника, прослушанных целиком
    practice = employees * SAMPLE_PER_EMPLOYEE * full / len(audio)
    return {
        "employees": employees,
        "practice_min": round(practice / 60, 1),
        "practice_coverage": min(1.0, employees * SAMPLE_PER_EMPLOYEE / len(audio)),
        "calls": len(audio),
        "full_listen_min": round(full / 60, 1),
        "avg_call_min": round(full / 60 / len(audio), 2),
        "by_markers_min": round(marks / 60, 1),
        "avg_review_sec": round(marks / len(audio), 0),
        "green_share": green / len(audio),
        "speedup": round(full / marks, 1) if marks else None,
        "params": {"context_sec": CONTEXT_SEC, "decide_sec": DECIDE_SEC, "answer_sec": ANSWER_SEC, "read_sec": READ_SEC},
    }
