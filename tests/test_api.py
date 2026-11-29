"""API без интерфейса: список, разбор, решение руководителя, заметка, итоговый разбор, сводка сотруднику."""
from fastapi.testclient import TestClient

from app import storage
from tests.test_workspace_ui import CL, make_call


def test_api_main_scenario(data_dir):
    storage.save_call(storage.compute_call_state(make_call(), CL))
    from app.api import app
    cl = TestClient(app)
    assert cl.get("/health").json()["ok"]
    assert any(i["id"] == "summary" for i in cl.get("/checklist").json())
    calls = cl.get("/calls").json()
    assert [c["id"] for c in calls] == ["ivanov/c1"] and calls[0]["status"] in ("Критично", "Внимание", "Норма")
    full = cl.get("/calls/ivanov/c1").json()
    f = next(x for x in full["findings"] if x["status"] == "pending")
    r = cl.post(f"/calls/ivanov/c1/findings/{f['id']}/decision", json={"action": "rejected", "comment": "адрес в вопросе"})
    assert r.status_code == 200
    assert next(x for x in cl.get("/calls/ivanov/c1").json()["findings"] if x["id"] == f["id"])["status"] == "rejected"
    other = next(x for x in full["findings"] if x["id"] != f["id"])
    cl.post(f"/calls/ivanov/c1/findings/{other['id']}/decision", json={"action": "confirmed", "comment": "обсудить"})
    fb = cl.get("/calls/ivanov/c1/feedback").json()
    assert [x["title"] for x in fb["to_discuss"]] == [other["title"]]  # снятое не попало в итоговый разбор
    assert cl.post("/calls/ivanov/c1/notes", json={"t": 5, "text": "Проговорите цену после акции"}).status_code == 200
    assert "ivanov" in [e["employee"] for e in cl.get("/employees").json()]
    assert "Над чем поработать" in cl.get("/employees/ivanov/feedback").text
    assert cl.get("/calls/nobody/x").status_code == 404
    assert cl.get("/decisions").json()[-1]["action"] == "note"
