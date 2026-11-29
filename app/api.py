"""REST API разбора звонков — всё, что делает интерфейс, без интерфейса. Документация Swagger: http://localhost:8000/docs
Запуск: uvicorn app.api:app --port 8000   (в Docker — сервис api в docker-compose.yml).
Те же функции и то же хранилище, что у интерфейса (data/calls, data/decisions.jsonl): решения через API видны в UI и наоборот."""
from __future__ import annotations

import datetime as dt
import re
import tempfile
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from app import feedback, storage
from app import team as teamdir
from app.review import load_checklist

ROOT = Path(__file__).resolve().parent.parent
storage.seed_demo_if_empty()
CL_NAME = "skynet_mentor"
CL = load_checklist(str(ROOT / "checklists" / f"{CL_NAME}.yaml"))
TITLES = {i["id"]: i["title"] for i in CL["items"]}
AUDIO = {".mp3", ".wav", ".m4a", ".ogg"}
STATUS = {"red": "Критично", "yellow": "Внимание", "green": "Норма"}

app = FastAPI(
    title="SkyNet Signal · разбор звонков",
    version="14",
    description=(
        "Агент разбирает звонок отдела продаж по чек-листу ментора SkyNet: для каждого замечания — реплика, момент записи "
        "и основание. Руководитель подтверждает, уточняет или снимает замечание; решения сохраняются в журнал и попадают "
        "в обратную связь сотруднику.\n\n"
        "**Типовой сценарий без интерфейса:** `POST /calls/analyze` (текст диалога) или `POST /calls/upload` (запись) → "
        "`GET /calls/{employee}/{call}` (замечания) → `POST …/findings/{id}/decision` (решение) → "
        "`GET …/feedback` (итоговый разбор для сотрудника).\n\n"
        "Модель разбора задаётся `LLM_PROFILE` в `.env` (gigachat | claude | local). Оценку считает код по весам пунктов чек-листа."),
    openapi_tags=[{"name": "Звонки"}, {"name": "Решения руководителя"}, {"name": "Сотрудники"}, {"name": "Служебное"}],
)


# ---------- модели ответа/запроса ----------
class CallSummary(BaseModel):
    id: str = Field(examples=["petrov/2026-11-26_1205_s05"])
    record_name: str = Field(description="Имя записи в стиле АТС: ID оператора-дата-время-ID звонка", examples=["OP112-20261126-120500-s05"])
    employee: str
    employee_name: str
    when: str = Field(examples=["26.11.2026 12:05"])
    duration_sec: float | None
    status: Literal["Критично", "Внимание", "Норма"]
    score: float | None = Field(description="0–10, считает код по весам пунктов чек-листа (критичный пункт — 2 балла, некритичный — 1; есть критичное замечание — не выше 3,0)")
    pending: int = Field(description="Замечаний, ждущих решения руководителя")


class AnalyzeRequest(BaseModel):
    employee: str = Field(description="Папка сотрудника (slug), например petrov; новый — будет создан", examples=["petrov"])
    title: str = Field("api_call", description="Имя звонка (латиница/цифры), например 2026-11-29_1015_lead42",
                       examples=["2026-11-29_1015_lead42"])
    dialog: str = Field(description="Диалог с ролями: строки «Оператор: …» / «Клиент: …»",
                        examples=["Оператор: Добрый день, компания SkyNet, меня зовут Анна.\nКлиент: Здравствуйте, сколько стоит "
                                  "интернет?\nОператор: «Хочу СкайНэт 400» — 2300 рублей на 120 дней, после — T-400, 1700 в "
                                  "месяц.\nКлиент: А после акции столько же?\nОператор: Давайте оформим заявку.\nКлиент: Хорошо."])


class Decision(BaseModel):
    action: Literal["confirmed", "edited", "rejected"] = Field(description="confirmed — верно, edited — уточнить, rejected — снять")
    comment: str = Field("", description="Комментарий руководителя (что обсудить с сотрудником, почему снято)")
    severity: Literal["critical", "minor"] | None = Field(None, description="Только для edited: новая критичность")
    why: str | None = Field(None, description="Только для edited: новая формулировка замечания")


class ManagerFinding(BaseModel):
    turn: int = Field(description="Номер реплики (поле idx в turns)")
    criterion: str = Field(description="ID пункта чек-листа, см. GET /checklist", examples=["summary"])
    severity: Literal["critical", "minor"] = "minor"
    comment: str = Field(description="Что не так")


class Note(BaseModel):
    t: float = Field(ge=0, description="Момент записи, секунды")
    text: str = Field(min_length=1, max_length=500, examples=["Назовите цену после акции до согласия клиента"])


# ---------- помощники ----------
def _summary(c: dict, team: dict) -> dict:
    return {"id": c["id"], "record_name": teamdir.record_name(c, team), "employee": c["employee"],
            "employee_name": teamdir.emp_name(c["employee"], team), "when": teamdir.call_when(c, team),
            "duration_sec": c.get("duration"), "status": STATUS[c["color"]], "score": c.get("score"),
            "pending": sum(f["status"] == "pending" for f in storage.active_findings(c))}


def _call_date(c: dict) -> dt.date | None:
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})_", c["id"])
    return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None


def _load(employee: str, call: str) -> dict:
    try:
        c = storage.load_call(f"{employee}/{call}")
    except FileNotFoundError:
        c = None
    if c is None:
        raise HTTPException(404, f"звонок {employee}/{call} не найден")
    return c


def _analyze_file(path: Path, employee: str) -> dict:
    from scripts.process_calls import process_one

    if employee not in teamdir.load()["employees"]:
        employee = teamdir.add_employee(employee)
    call = process_one(path, employee, CL, CL_NAME, coaching=True)
    storage.save_call(call)
    return call


# ---------- служебное ----------
@app.get("/health", tags=["Служебное"], summary="Сервис жив")
def health() -> dict:
    from app.llm import LLM
    return {"ok": True, "calls": len(storage.list_calls()), "model": LLM().human_label}


@app.get("/checklist", tags=["Служебное"], summary="Пункты чек-листа ментора (ID, название, критичность, вес)")
def checklist() -> list[dict]:
    return [{"id": i["id"], "title": i["title"], "severity": i.get("severity", "minor"), "kind": i.get("kind", "check"),
             "weight": storage.WEIGHT.get(i.get("severity", "minor"), 1), "fail_hint": i.get("fail_hint", "")}
            for i in CL["items"]]


# ---------- звонки ----------
@app.get("/calls", tags=["Звонки"], response_model=list[CallSummary], summary="Список звонков с фильтрами и страницами")
def list_calls(employee: str | None = None, status: Literal["Критично", "Внимание", "Норма"] | None = None,
               pending_only: bool = Query(False, description="Только звонки, где ждут решения руководителя"),
               date_from: dt.date | None = None, date_to: dt.date | None = None,
               q: str | None = Query(None, description="Поиск по выжимке и замечаниям"),
               limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)) -> list[dict]:
    team = teamdir.load()
    out = []
    for c in sorted(storage.list_calls(), key=lambda c: c["id"], reverse=True):
        if employee and c["employee"] != employee:
            continue
        if status and STATUS[c["color"]] != status:
            continue
        d = _call_date(c)
        if (date_from and (d is None or d < date_from)) or (date_to and (d is None or d > date_to)):
            continue
        if pending_only and not any(f["status"] == "pending" for f in storage.active_findings(c)):
            continue
        if q and q.lower() not in (" ".join(c.get("summary") or []) + " " + " ".join(f.get("why", "") for f in c["findings"])).lower():
            continue
        out.append(_summary(c, team))
    return out[offset:offset + limit]


@app.post("/calls/analyze", tags=["Звонки"], summary="Разобрать текстовый диалог с ролями (учебный диалог)")
def analyze(req: AnalyzeRequest) -> dict:
    title = re.sub(r"[^\w.-]+", "_", req.title).strip("_") or "api_call"
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / f"{title}.txt"
        p.write_text(req.dialog, encoding="utf-8")
        try:
            call = _analyze_file(p, req.employee)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(502, f"разбор не выполнен: {type(e).__name__}: {str(e)[:200]}") from e
    return call


@app.post("/calls/upload", tags=["Звонки"], summary="Загрузить запись (mp3/wav/m4a/ogg) или текст (.txt/.json) и разобрать")
def upload(employee: str = Form(..., description="Папка сотрудника, например petrov"), file: UploadFile = File(...)) -> dict:
    suffix = Path(file.filename or "call.txt").suffix.lower()
    if suffix not in AUDIO | {".txt", ".json"}:
        raise HTTPException(415, "поддерживаются mp3, wav, m4a, ogg, txt, json")
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / Path(file.filename).name
        p.write_bytes(file.file.read())
        try:
            return _analyze_file(p, employee)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(502, f"разбор не выполнен: {type(e).__name__}: {str(e)[:200]}") from e


@app.get("/calls/{employee}/{call}", tags=["Звонки"], summary="Полный разбор: реплики, замечания с основанием, чек-лист, пары «вопрос → ответ»")
def get_call(employee: str, call: str) -> dict:
    return _load(employee, call)


@app.get("/calls/{employee}/{call}/feedback", tags=["Звонки"],
         summary="Итоговый разбор для сотрудника: только подтверждённые/уточнённые замечания, снятые не попадают")
def call_feedback(employee: str, call: str) -> dict:
    c = _load(employee, call)
    by = {t["idx"]: t for t in c["turns"]}
    better = {a["finding_id"]: a["better_phrase"] for a in (c.get("coaching") or {}).get("action_items", [])}
    items = []
    for f in c["findings"]:
        if f["status"] not in ("confirmed", "edited"):
            continue
        items.append({"title": f["title"], "severity": f["severity"], "at": feedback.mmss(f.get("t_start")),
                      "discuss_turns": [{"idx": k, "role": by[k]["role"], "text": by[k]["text"]} for k in f.get("turns", []) if k in by],
                      "what_was_missed": f["why"], "manager_comment": f.get("comment", ""),
                      "better_phrase": better.get(f["id"])})
    return {"call": _summary(c, teamdir.load()), "pending_decisions": sum(f["status"] == "pending" for f in c["findings"]),
            "to_discuss": items, "manager_notes": c.get("notes") or []}


# ---------- решения руководителя ----------
@app.post("/calls/{employee}/{call}/findings/{finding_id}/decision", tags=["Решения руководителя"],
          summary="Подтвердить / уточнить / снять замечание; цвет и оценка пересчитываются, решение — в журнал")
def decide(employee: str, call: str, finding_id: str, d: Decision) -> dict:
    c = _load(employee, call)
    if not any(f["id"] == finding_id for f in c["findings"]):
        raise HTTPException(404, f"замечание {finding_id} не найдено")
    c = storage.decide(c["id"], finding_id, d.action, d.comment, CL, severity=d.severity, why=d.why)
    return _summary(c, teamdir.load())


@app.post("/calls/{employee}/{call}/findings", tags=["Решения руководителя"],
          summary="Добавить своё замечание (агент пропустил) — учитывается как пропуск агента в паспорте доверия")
def add_finding(employee: str, call: str, m: ManagerFinding) -> dict:
    c = _load(employee, call)
    if m.criterion not in TITLES:
        raise HTTPException(422, f"нет такого пункта: {m.criterion}; см. GET /checklist")
    c = storage.add_manager_finding(c["id"], m.turn, m.criterion, TITLES[m.criterion], m.severity, m.comment, CL)
    return _summary(c, teamdir.load())


@app.post("/calls/{employee}/{call}/notes", tags=["Решения руководителя"],
          summary="Заметка руководителя на таймкоде (работа над ошибками); на оценку не влияет")
def add_note(employee: str, call: str, n: Note) -> dict:
    c = storage.add_note(_load(employee, call)["id"], n.t, n.text)
    return {"notes": c["notes"]}


@app.get("/decisions", tags=["Решения руководителя"], summary="Журнал решений руководителя")
def decisions(limit: int = Query(100, ge=1, le=1000)) -> list[dict]:
    return storage.load_decisions()[-limit:]


@app.get("/trust", tags=["Решения руководителя"], summary="Паспорт доверия: точность агента по пунктам по решениям руководителя")
def trust() -> dict:
    return storage.get_calibration_stats()


# ---------- сотрудники ----------
@app.get("/employees", tags=["Сотрудники"], summary="Сотрудники: ID, звонков, ждут решения, средняя оценка")
def employees() -> list[dict]:
    team = teamdir.load()
    by: dict[str, list[dict]] = {}
    for c in storage.list_calls():
        by.setdefault(c["employee"], []).append(c)
    return [{"employee": e, "name": teamdir.emp_name(e, team), "id": teamdir.emp_id(e, team), "calls": len(cs),
             "pending_calls": sum(c["color"] != "green" and any(f["status"] == "pending" for f in storage.active_findings(c)) for c in cs),
             "avg_score": round(sum(c.get("score", 0) for c in cs) / len(cs), 1)} for e, cs in sorted(by.items())]


@app.get("/employees/{employee}/feedback", tags=["Сотрудники"], response_class=PlainTextResponse,
         summary="Сводка сотруднику за период: что получается, три частые ошибки с примером и «как сказать лучше»")
def employee_feedback(employee: str, date_from: dt.date | None = None, date_to: dt.date | None = None,
                      only_confirmed: bool = Query(False, description="Только замечания, подтверждённые руководителем")) -> str:
    calls = [c for c in storage.list_calls() if c["employee"] == employee]
    if not calls:
        raise HTTPException(404, f"нет звонков сотрудника {employee}")
    if date_from or date_to:
        calls = [c for c in calls if (d := _call_date(c)) is None
                 or ((not date_from or d >= date_from) and (not date_to or d <= date_to))]
    period = f"за {date_from or '…'} – {date_to or '…'}" if (date_from or date_to) else "за всё время"
    return feedback.feedback_text(employee, calls, period, CL, only_confirmed)
