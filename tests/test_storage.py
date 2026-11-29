from app import storage
from app.review import load_checklist
from tests.conftest import make_call

CL = load_checklist()


def test_color_and_score_ignore_rejected(data_dir):
    call = storage.compute_call_state(make_call(), CL)
    assert call["color"] == "red" and call["score"] <= 3.0
    storage.save_call(call)
    storage.decide(call["id"], "f1", "rejected", "адрес подтверждён вопросом", CL)
    c = storage.decide(call["id"], "f2", "rejected", "", CL)
    assert c["color"] == "yellow"  # остался только minor
    assert c["score"] > 3.0
    c = storage.decide(call["id"], "f3", "rejected", "", CL)
    assert c["color"] == "green" and c["score"] == 10.0


def test_decisions_log_and_calibration(data_dir):
    call = storage.compute_call_state(make_call(), CL)
    storage.save_call(call)
    storage.decide(call["id"], "f1", "rejected", "адрес подтверждён вопросом", CL)
    storage.decide(call["id"], "f2", "confirmed", "", CL)
    storage.decide(call["id"], "f3", "edited", "мелочь", CL, severity="minor", why="не подвёл итог")
    storage.add_manager_finding(call["id"], 5, "equipment", "Оборудование", "critical", "не спросил про роутер", CL)
    log = storage.load_decisions()
    assert [d["action"] for d in log] == ["rejected", "confirmed", "edited", "added_by_manager"]
    assert log[0]["turn_texts"] == ["[3] operator: Мы про дом восемь на Лесной?"]
    st = storage.get_calibration_stats()
    assert st["address"]["rejected"] == 1 and st["address"]["precision"] == 0.0
    assert st["address"]["precedents"][0]["manager_comment"] == "адрес подтверждён вопросом"
    assert st["question_answered"]["precision"] == 1.0
    assert st["closing"]["edited"] == 1 and st["closing"]["precision"] == 1.0
    assert st["equipment"]["missed_by_agent"] == 1 and st["equipment"]["recall_est"] == 0.0


def test_last_decision_wins(data_dir):
    call = storage.compute_call_state(make_call(), CL)
    storage.save_call(call)
    storage.decide(call["id"], "f1", "rejected", "", CL)
    storage.decide(call["id"], "f1", "confirmed", "передумал", CL)
    st = storage.get_calibration_stats()
    assert st["address"]["rejected"] == 0 and st["address"]["confirmed"] == 1


def test_manager_note_does_not_change_score(tmp_path, monkeypatch):
    import json
    from app import storage
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    call = {"id": "ivanova/c1", "employee": "ivanova", "turns": [{"idx": 1, "role": "operator", "text": "Добрый день", "start": 0.0}],
            "findings": [], "color": "green", "score": 10.0}
    storage.save_call(call)
    c = storage.add_note("ivanova/c1", 12.3, "  Поздоровайтесь по скрипту  ")
    assert c["notes"] == [{"id": "n1", "t": 12.3, "text": "Поздоровайтесь по скрипту", "created_at": c["notes"][0]["created_at"]}]
    assert (c["color"], c["score"]) == ("green", 10.0)
    d = [json.loads(l) for l in (tmp_path / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert d[-1]["action"] == "note" and d[-1]["t"] == 12.3
    assert "note" not in storage.get_calibration_stats(d)


def test_seed_demo_into_empty_cabinet(tmp_path, monkeypatch):
    from pathlib import Path
    import pytest
    from app import storage
    if not (Path(__file__).resolve().parent.parent / "demo" / "calls").exists():
        pytest.skip("демо-набор не входит в публичный репозиторий")
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    monkeypatch.setenv("SEED_DEMO", "1")
    n = storage.seed_demo_if_empty()
    assert n >= 30 and len(storage.list_calls()) == n
    assert all(f["status"] == "pending" for c in storage.list_calls() for f in c["findings"])
    assert storage.seed_demo_if_empty() == 0  # не пустой — не трогаем
