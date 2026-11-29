"""Контракт данных: звонок (data/calls/<employee>/<call>.json) и журнал решений руководителя (data/decisions.jsonl).

Единственное место, где читаются и пишутся эти файлы, — UI, конвейер и тесты ходят только через этот модуль.

Звонок:
{
  "id": "ivanov/2026-11-27_1432", "employee": "ivanov", "audio": "calls/ivanov/2026-11-27_1432.mp3" | null,
  "duration": 174.2, "asr": {"model": "...", "roles_method": "stereo|llm|pauses|text"},
  "checklist": "sales", "summary": ["строка", ...], "turns": [{"idx", "role", "text", "start", "end"}],
  "na": ["objections"],                         # пункты «не применимо»
  "findings": [{ "id", "criterion", "title", "severity", "turns", "t_start", "t_end", "linked_t", "lag_turns",
                 "lag_sec", "why", "evidence", "tariff_ref", "source": "agent|manager",
                 "status": "pending|confirmed|edited|rejected", "comment", "decided_at" }],
  "coaching": {"good_points": [...], "action_items": [{"finding_id", "better_phrase"}]},
  "color": "red|yellow|green", "score": 0..10, "processed_at": "..."
}
"""
from __future__ import annotations

import json
import os
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("QA_DATA_DIR", ROOT / "data"))
ACTIVE = {"pending", "confirmed", "edited"}
ACTIONS = {"confirmed", "edited", "rejected", "added_by_manager"}
WEIGHT = {"critical": 2, "minor": 1}


def calls_dir() -> Path:
    return DATA_DIR / "calls"


def decisions_path() -> Path:
    return DATA_DIR / "decisions.jsonl"


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ---------- демо-набор ----------
def seed_demo_if_empty() -> int:
    """Пустой кабинет (первый запуск из публичного репозитория) -> готовые разборы 32 учебных звонков из demo/calls
    и их записи из calls/. Решения руководителя в демо сброшены. Ключ модели для просмотра и решений не нужен."""
    import shutil

    root = Path(__file__).resolve().parent.parent
    demo = root / "demo" / "calls"
    if os.getenv("SEED_DEMO", "1") == "0" or not demo.exists():
        return 0
    fresh = not any(calls_dir().glob("*/*.json"))
    audio_roots = [Path(os.getenv("CALLS_SRC", "/calls")), root / "calls"]
    n = 0
    for f in demo.glob("*/*.json"):
        out = calls_dir() / f.parent.name
        if fresh:
            out.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, out / f.name)
            n += 1
        # запись докладываем и потом: API и интерфейс стартуют параллельно, у одного из них записей может не быть
        if (out / f.name).exists() and not (out / f"{f.stem}.mp3").exists():
            for r in audio_roots:
                a = r / f.parent.name / f"{f.stem}.mp3"
                if a.exists():
                    shutil.copy2(a, out / a.name)
                    break
    return n


# ---------- звонки ----------

def call_path(call_id: str) -> Path:
    return calls_dir() / f"{call_id}.json"


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def save_call(call: dict) -> None:
    _atomic_write(call_path(call["id"]), json.dumps(call, ensure_ascii=False, indent=2))


def load_call(call_id: str) -> dict:
    return json.loads(call_path(call_id).read_text(encoding="utf-8"))


def delete_call(call_id: str) -> Path:
    """Убрать звонок из кабинета: разбор, запись и её копию для плеера переносим в data/archive/deleted/<время>/
    (ничего не стирается — случайное удаление можно отменить, вернув файлы). Решения руководителя остаются в журнале."""
    import shutil
    from datetime import datetime

    src = call_path(call_id)
    if not src.exists():
        raise FileNotFoundError(call_id)
    call = json.loads(src.read_text(encoding="utf-8"))
    dst = DATA_DIR / "archive" / "deleted" / datetime.now().strftime("%Y%m%d-%H%M%S") / call_id.split("/", 1)[0]
    dst.mkdir(parents=True, exist_ok=True)
    files = [src]
    if call.get("audio"):
        audio = DATA_DIR / call["audio"]
        files += [audio, audio.with_suffix(".player.mp3")]
    for f in files:
        if f.exists():
            shutil.move(str(f), str(dst / f.name))
    return dst


def list_employees() -> list[str]:
    d = calls_dir()
    return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.exists() else []


def list_calls(employee: str | None = None) -> list[dict]:
    d = calls_dir()
    if not d.exists():
        return []
    pattern = f"{employee}/*.json" if employee else "*/*.json"
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob(pattern))]


# ---------- состояние звонка ----------

def active_findings(call: dict) -> list[dict]:
    return [f for f in call.get("findings", []) if f.get("status") in ACTIVE]


def compute_call_state(call: dict, checklist: dict | None = None) -> dict:
    """Детерминированный пересчёт цвета и оценки. Снятые (rejected) замечания не учитываются вовсе."""
    act = active_findings(call)
    crit = [f for f in act if f.get("severity") == "critical"]
    call["color"] = "red" if crit else ("yellow" if act else "green")
    if checklist:
        items = [i for i in checklist["items"] if i.get("kind", "check") in ("check", "pair")
                 and i["id"] not in set(call.get("na", []))]
        bad = {f["criterion"] for f in act}
        total = sum(i.get("weight", WEIGHT.get(i.get("severity", "minor"), 1)) for i in items)
        got = sum(i.get("weight", WEIGHT.get(i.get("severity", "minor"), 1)) for i in items if i["id"] not in bad)
        score = 10 * got / total if total else 10.0
        call["score"] = round(min(score, 3.0) if crit else score, 1)
    return call


# ---------- решения руководителя ----------

def _append_decision(rec: dict) -> None:
    p = decisions_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_decisions() -> list[dict]:
    p = decisions_path()
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _turn_texts(call: dict, idxs: list[int]) -> list[str]:
    by = {t["idx"]: t for t in call.get("turns", [])}
    return [f"[{k}] {by[k]['role']}: {by[k]['text']}" for k in idxs if k in by]


def decide(call_id: str, finding_id: str, action: str, comment: str = "", checklist: dict | None = None,
           severity: str | None = None, why: str | None = None) -> dict:
    """Подтвердить / уточнить / отклонить замечание. Пишет журнал, обновляет и пересчитывает звонок."""
    if action not in {"confirmed", "edited", "rejected"}:
        raise ValueError(action)
    call = load_call(call_id)
    f = next(x for x in call["findings"] if x["id"] == finding_id)
    original_why = f.get("why", "")
    f["status"], f["comment"], f["decided_at"] = action, comment, now()
    if action == "edited":
        if severity:
            f["severity"] = severity
        if why:
            f["why"] = why
    _append_decision({
        "timestamp": f["decided_at"], "call_id": call_id, "employee": call["employee"], "finding_id": finding_id,
        "criterion": f["criterion"], "action": action, "source": f.get("source", "agent"),
        "original_why": original_why, "manager_comment": comment, "turn_texts": _turn_texts(call, f.get("turns", [])),
    })
    save_call(compute_call_state(call, checklist))
    return call


def add_manager_finding(call_id: str, turn_idx: int, criterion: str, title: str, severity: str, comment: str,
                        checklist: dict | None = None) -> dict:
    """Замечание руководителя на то, что агент пропустил (оценка recall)."""
    call = load_call(call_id)
    t = next((x for x in call["turns"] if x["idx"] == turn_idx), None)
    fid = f"m{sum(1 for x in call['findings'] if x.get('source') == 'manager') + 1}"
    finding = {
        "id": fid, "criterion": criterion, "title": title, "severity": severity, "turns": [turn_idx],
        "t_start": t.get("start") if t else None, "t_end": t.get("end") if t else None, "linked_t": None,
        "lag_turns": None, "lag_sec": None, "why": comment, "evidence": t["text"] if t else "", "tariff_ref": None,
        "source": "manager", "status": "confirmed", "comment": comment, "decided_at": now(),
    }
    call["findings"].append(finding)
    _append_decision({
        "timestamp": finding["decided_at"], "call_id": call_id, "employee": call["employee"], "finding_id": fid,
        "criterion": criterion, "action": "added_by_manager", "source": "manager", "original_why": "",
        "manager_comment": comment, "turn_texts": _turn_texts(call, [turn_idx]),
    })
    save_call(compute_call_state(call, checklist))
    return call


def add_note(call_id: str, t: float, text: str) -> dict:
    """Заметка руководителя на таймкоде («работа над ошибками»): не замечание агента и не пропуск — на оценку, светофор
    и паспорт доверия не влияет; пишется в журнал и попадает в карточку оператора."""
    text = (text or "").strip()
    if not text:
        raise ValueError("пустая заметка")
    call = load_call(call_id)
    notes = call.setdefault("notes", [])
    note = {"id": f"n{len(notes) + 1}", "t": round(max(0.0, float(t)), 1), "text": text[:500], "created_at": now()}
    notes.append(note)
    near = min(call.get("turns") or [], key=lambda x: abs((x.get("start") or 0) - note["t"]), default=None)
    _append_decision({
        "timestamp": note["created_at"], "call_id": call_id, "employee": call["employee"], "finding_id": note["id"],
        "criterion": "note", "action": "note", "source": "manager", "original_why": "", "manager_comment": note["text"],
        "turn_texts": _turn_texts(call, [near["idx"]]) if near else [], "t": note["t"],
    })
    save_call(call)
    return call


# ---------- паспорт доверия ----------

def get_calibration_stats(decisions: list[dict] | None = None, last_n: int = 3) -> dict[str, dict]:
    """По каждому критерию: сколько подтверждено/уточнено/отклонено/добавлено вручную, precision и прецеденты.

    precision = (confirmed + edited) / (confirmed + edited + rejected) — уточнённое замечание по сути верное.
    precision_strict = confirmed / (confirmed + rejected) — без учёта уточнённых.
    Учитывается ПОСЛЕДНЕЕ решение по каждому замечанию (руководитель мог передумать).
    """
    decisions = load_decisions() if decisions is None else decisions
    last: dict[tuple[str, str], dict] = {}
    for d in decisions:
        last[(d["call_id"], d["finding_id"])] = d
    stats: dict[str, dict] = defaultdict(lambda: {"confirmed": 0, "edited": 0, "rejected": 0, "missed_by_agent": 0,
                                                  "precedents": []})
    for d in sorted(last.values(), key=lambda x: x["timestamp"]):
        if d["action"] == "note":
            continue  # заметки руководителя на таймкоде — не оценка работы агента
        s = stats[d["criterion"]]
        if d["action"] == "added_by_manager":
            s["missed_by_agent"] += 1
        elif d.get("source", "agent") == "agent":
            s[d["action"]] += 1
            if d["action"] == "rejected":
                s["precedents"].append({"turn_texts": d["turn_texts"], "original_why": d["original_why"],
                                        "manager_comment": d["manager_comment"], "call_id": d["call_id"]})
    out = {}
    for crit, s in stats.items():
        ok, rej = s["confirmed"] + s["edited"], s["rejected"]
        found = ok + s["missed_by_agent"]
        out[crit] = {**s, "precedents": s["precedents"][-last_n:],
                     "precision": ok / (ok + rej) if ok + rej else None,
                     "precision_strict": s["confirmed"] / (s["confirmed"] + rej) if s["confirmed"] + rej else None,
                     "recall_est": ok / found if found else None}
    return out
