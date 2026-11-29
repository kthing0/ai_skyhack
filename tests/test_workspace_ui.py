"""Сквозной тест рабочего места (Streamlit AppTest, без браузера и без LLM).
Сценарий задания «Адрес спрятался в вопросе»: руководитель снимает замечание агента по адресу."""
from streamlit.testing.v1 import AppTest

from app import storage
from app.review import load_checklist
from tests.conftest import make_call

CL = load_checklist()


def _app():
    return AppTest.from_file("../app/ui.py", default_timeout=60)


def test_all_screens_render(data_dir):
    storage.save_call(storage.compute_call_state(make_call(), CL))
    for screen in ["Команда", "Разбор звонка", "Карточка оператора", "Паспорт доверия", "Загрузить звонки"]:
        at = _app()
        at.session_state["screen"] = screen
        at.run()
        assert not at.exception, (screen, at.exception)


def test_reject_address_flow(data_dir):
    storage.save_call(storage.compute_call_state(make_call(), CL))
    at = _app()
    at.session_state["screen"] = "Разбор звонка"
    at.run()
    assert not at.exception
    assert storage.load_call("ivanov/c1")["color"] == "red"
    # подтверждаем «поздний ответ», уточняем «завершение», снимаем «адрес»
    next(b for b in at.button if b.key == "ok_f2").click().run()
    next(b for b in at.button if b.key == "ed_f3").click().run()
    next(b for b in at.button if b.key == "rej_f1").click().run()
    assert not at.exception
    call = storage.load_call("ivanov/c1")
    st = {f["id"]: f["status"] for f in call["findings"]}
    assert st == {"f1": "rejected", "f2": "confirmed", "f3": "edited"}
    assert call["color"] == "red"  # f2 (деньги, поздно) остаётся критичным
    # карточка оператора: снятого замечания нет, подтверждённое и уточнённое есть
    at.session_state["screen"] = "Карточка оператора"
    at.run()
    md = " ".join(m.value for m in at.markdown)
    assert "Ответы на вопросы клиента" in md and "Завершение" in md
    assert "Адрес подключения" not in md
    assert "После акции — 1700" in md  # «как сказать лучше» из коучинга
    # паспорт доверия: точность по адресу 0%, по вопросам 100%
    at.session_state["screen"] = "Паспорт доверия"
    at.run()
    df = next(d.value for d in at.dataframe if "Снято" in d.value.columns)  # таблица «по вашим решениям»
    row = df[df["Пункт"] == "Адрес подключения"].iloc[0]
    assert row["Снято"] == 1 and row["Замечание верно"] == "0%"
    assert "адрес" in " ".join(m.value for m in at.markdown).lower()  # прецедент калибровки показан


def test_next_call_button_switches_call(data_dir):
    a = make_call()
    b = make_call()
    b["id"], b["employee"] = "petrov/c2", "petrov"
    for c in (a, b):
        storage.save_call(storage.compute_call_state(c, CL))
    at = _app()
    at.session_state["screen"] = "Разбор звонка"
    at.session_state["call_id"] = "ivanov/c1"
    at.run()
    nxt = next(x for x in at.button if x.label.startswith("Следующий звонок"))
    nxt.click().run()
    assert not at.exception
    assert at.session_state["call_id"] == "petrov/c2"
    assert any(x.label.startswith("← ") and "все звонки" in x.label for x in at.button)  # возврат к профилю оператора


def test_employee_search_and_profile(data_dir):
    a = make_call()
    b = make_call()
    b["id"], b["employee"] = "petrov/2026-11-27_1000_x", "petrov"
    for c in (a, b):
        storage.save_call(storage.compute_call_state(c, CL))
    at = _app()
    at.run()
    at.text_input(key="emp_q").input("Петр").run()  # поиск на «Команде» — по ФИО или ID
    names = [x.key for x in at.button if (x.key or "").startswith("emp_")]
    assert names == ["emp_petrov"]
    next(x for x in at.button if x.key == "emp_petrov").click().run()
    assert at.session_state["screen"] == "Сотрудник" and at.session_state["emp"] == "petrov"
    import datetime as dt
    at.date_input(key="emp_day_petrov").set_value((dt.date(2026, 11, 20), dt.date(2026, 11, 28))).run()
    assert any((x.key or "") == "open_tile_petrov/2026-11-27_1000_x" for x in at.button)  # плитка звонка
    assert "-20261127-100000-x" in " ".join(m.value for m in at.markdown)  # имя записи в стиле АТС: ID-дата-время-ID звонка
    at.date_input(key="emp_day_petrov").set_value((dt.date(2026, 11, 28), dt.date(2026, 11, 28))).run()
    assert not any((x.key or "").startswith("open_tile_") for x in at.button)  # другой день — звонка нет
    at.date_input(key="emp_day_petrov").set_value((dt.date(2026, 11, 20), dt.date(2026, 11, 28))).run()
    at.text_input(key="emp_q_petrov").input("нет-такого").run()
    assert not any((x.key or "").startswith("open_tile_") for x in at.button)
    at.text_input(key="emp_q_petrov").input("").run()
    next(x for x in at.button if x.key == "open_tile_petrov/2026-11-27_1000_x").click().run()
    assert not at.exception and at.session_state["call_id"] == "petrov/2026-11-27_1000_x"


def test_manager_note_from_player_row(data_dir):
    import json
    storage.save_call(storage.compute_call_state(make_call(), CL))
    at = _app()
    at.session_state["screen"] = "Разбор звонка"
    at.run()
    before = (storage.load_call("ivanov/c1")["color"], storage.load_call("ivanov/c1")["score"])
    at.text_input(key="note_bridge").input(json.dumps({"call": "ivanov/c1", "t": 7.0, "text": "Назовите цену после акции"})).run()
    assert not at.exception
    c = storage.load_call("ivanov/c1")
    assert [n["text"] for n in c["notes"]] == ["Назовите цену после акции"] and (c["color"], c["score"]) == before
    at.session_state["screen"] = "Карточка оператора"
    at.run()
    assert "Работа над ошибками" in " ".join(m.value for m in at.markdown)


def test_delete_call_with_confirmation(data_dir):
    storage.save_call(storage.compute_call_state(make_call(), CL))
    at = _app()
    at.session_state["screen"] = "Разбор звонка"
    at.run()
    assert storage.list_calls()
    next(b for b in at.button if b.key == "del_ivanov/c1").click().run()   # кнопка внутри подтверждения
    assert not at.exception
    assert storage.list_calls() == []
    assert list((storage.DATA_DIR / "archive" / "deleted").rglob("c1.json"))  # не стёрт, а в архиве
    assert at.session_state["screen"] == "Команда"



def test_employee_tab_pick_from_search(data_dir):
    """Вкладка «Сотрудник» без выбранного сотрудника -> выбор в поиске открывает профиль (регрессия 29.11)."""
    storage.save_call(storage.compute_call_state(make_call(), CL))
    at = _app()
    at.session_state["screen"] = "Сотрудник"
    at.run()
    at.selectbox(key="emp_pick").select("ivanov").run()
    assert not at.exception
    assert at.session_state["emp"] == "ivanov"
    assert any((x.key or "").startswith("open_tile_") or "звонк" in str(x.value) for x in list(at.button) + list(at.markdown))
