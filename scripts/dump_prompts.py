"""Генерирует docs/PROMPTS.md из кода — ровно тот текст, который уходит в модель.  python -m scripts.dump_prompts"""
import inspect
import json
from pathlib import Path

from app.asr import ROLE_SYSTEM
from app.dialog import format_numbered
from app.price_check import PRICES_SYSTEM
from app.review import FACTS_SYSTEM, OBJECTION_SYSTEM, PAIRS_SYSTEM, build_system, coach, load_checklist, tariffs_digest

F = "````"
ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    cl = load_checklist(ROOT / "checklists" / "skynet_mentor.yaml")
    digest, ref = tariffs_digest()
    rows = [json.loads(l) for l in (ROOT / "eval/data/sales_benchmark.jsonl").read_text(encoding="utf-8").splitlines()]
    s02 = next(r for r in rows if r["id"] == "s02")
    prec = {"address": [{"turn_texts": ["[5] operator: Мы про дом восемь на Лесной?", "[6] client: Да, всё верно."],
                         "original_why": "адрес не уточнён", "manager_comment": "адрес подтверждён вопросом"}]}
    coach_src = inspect.getsource(coach)
    md = f"""# Промпты агента разбора звонков продаж

> Сгенерировано из кода (`python -m scripts.dump_prompts`): ровно тот текст, который уходит в модель `qwen3.5:9b`.
> Источники: `app/review.py` (`build_system`, `PAIRS_SYSTEM`, `coach`), `app/asr.py` (`ROLE_SYSTEM`), чек-лист `checklists/sales.yaml`,
> справочник `data/skynet_tariffs.yaml` ({ref['url'] if ref else '—'}, просмотр {ref['fetched_at'] if ref else '—'}) и `data/training_assumptions.yaml`.

Общие параметры: OpenAI-совместимый API Ollama, `temperature=0`, `reasoning_effort="none"` (размышления выключены).
Принцип: **модель извлекает факты и номера реплик, решения принимает код.** Цитаты подставляются по номерам реплик,
критичность «вопрос → ответ» и «цена после акции» считается детерминированно (`pair_severity`, `price_after_promo_rule`),
светофор и оценку считает `app/storage.compute_call_state`.

## 1. Разбор по чек-листу ментора (system; user — пронумерованный диалог; при > 9 пунктах — две группы)
С прецедентами калибровки (пример: руководитель снял одно замечание по адресу):
{F}text
{build_system(cl, digest, prec)}
{F}

Пример user-сообщения (диалог s02 из бенчмарка, сценарий «ответ через две реплики»):
{F}text
{format_numbered(s02['dialog'])}
{F}

## 2. Детектор «вопрос клиента → ответ» (system; user — тот же диалог)
{F}text
{PAIRS_SYSTEM}
{F}

## 2а. Факты (номера реплик → правила в коде: цена после акции, адрес, резюме)
{F}text
{FACTS_SYSTEM}
{F}

## 2б. Ценовые факты (→ сверка кодом со справочником, app/price_check.py)
{F}text
{PRICES_SYSTEM}
{F}

## 2в. Возражения (только если общий проход дал «не применимо», а у клиента есть признак сомнения)
Код находит реплики клиента с сомнением («дорого», «подумаю», «обсудить с мужем»…) и следующую реплику специалиста;
модель классифицирует действие специалиста, код проверяет метку по тексту реплики и решает «отработал / нет».
{F}text
{OBJECTION_SYSTEM}
{F}

## 3. Роли в моно-записи (system; user — пронумерованные фрагменты распознанной речи)
Используется вместе с кластеризацией голосов (ECAPA): LLM голосует, какой из двух голосов — специалист.
{F}text
{ROLE_SYSTEM}
{F}

## 4. Выжимка и коучинг (JSON)
{F}python
{coach_src}
{F}
"""
    (ROOT / "docs/PROMPTS.md").write_text(md, encoding="utf-8")
    print("docs/PROMPTS.md обновлён", len(md), "символов")


if __name__ == "__main__":
    main()
