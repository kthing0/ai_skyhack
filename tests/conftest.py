import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def make_call(call_id: str = "ivanov/c1") -> dict:
    """Звонок по сценарию задания «Адрес спрятался в вопросе» + «Ответ через две реплики». Без LLM."""
    turns = [
        {"idx": 1, "role": "operator", "text": "Добрый день, SkyNet, меня зовут Ольга.", "start": 0.0, "end": 3.0},
        {"idx": 2, "role": "client", "text": "Хотим подключить интернет.", "start": 3.5, "end": 5.0},
        {"idx": 3, "role": "operator", "text": "Мы про дом восемь на Лесной?", "start": 5.5, "end": 7.0},
        {"idx": 4, "role": "client", "text": "Да, всё верно.", "start": 7.5, "end": 8.5},
        {"idx": 5, "role": "operator", "text": "Хочу СкайНэт 400, 2300 рублей за 120 дней.", "start": 9.0, "end": 12.0},
        {"idx": 6, "role": "client", "text": "А после акции сколько?", "start": 12.5, "end": 14.0},
        {"idx": 7, "role": "operator", "text": "Давайте оформим заявку, техник завтра.", "start": 14.5, "end": 17.0},
        {"idx": 8, "role": "client", "text": "Хорошо.", "start": 17.5, "end": 18.0},
        {"idx": 9, "role": "operator", "text": "Заявка оформлена.", "start": 18.5, "end": 20.0},
        {"idx": 10, "role": "operator", "text": "После акции 1700 рублей в месяц. Всего доброго!", "start": 41.0, "end": 44.0},
    ]
    def f(fid, crit, title, sev, refs, why, linked=None, lag=None):
        by = {t["idx"]: t for t in turns}
        return {"id": fid, "criterion": crit, "title": title, "severity": sev, "turns": refs,
                "t_start": by[refs[0]]["start"] if refs else None, "t_end": by[refs[0]]["end"] if refs else None,
                "linked_t": linked, "lag_turns": None, "lag_sec": lag, "why": why, "evidence": "", "tariff_ref": None,
                "source": "agent", "status": "pending", "comment": "", "decided_at": None}
    return {
        "id": call_id, "employee": call_id.split("/")[0], "audio": None, "duration": 44.0,
        "asr": {"roles_method": "text"}, "checklist": "sales", "summary": ["Клиент подключает интернет."],
        "turns": turns, "na": ["objections"], "flags": [],
        "findings": [
            f("f1", "address", "Адрес подключения", "critical", [3], "адрес не уточнён"),
            f("f2", "question_answered", "Ответы на вопросы клиента", "critical", [6, 10],
              "ответ на «цена после акции» через 4 реплики, после попытки оформить заявку", linked=41.0, lag=27.0),
            f("f3", "closing", "Завершение", "minor", [10], "нет итога"),
        ],
        "coaching": {"good_points": ["[3] адрес подтверждён вопросом"],
                     "action_items": [{"finding_id": "f2", "better_phrase": "После акции — 1700 ₽/мес, оформляем?"}]},
    }


@pytest.fixture()
def data_dir(tmp_path, monkeypatch):
    from app import storage

    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    monkeypatch.setenv("SEED_DEMO", "0")  # тесты начинают с пустого кабинета
    return tmp_path
