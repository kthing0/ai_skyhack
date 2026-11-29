"""Сотрудники и подписи звонков для экранов: «Кузнецова Екатерина · 24.11 10:04 · 2:04» вместо имён папок и файлов.
Справочник — data/team.yaml (папка с записями -> имя); новые сотрудники дописываются с экрана загрузки."""
from __future__ import annotations

import re
from pathlib import Path

import yaml

from app import storage

ROOT = Path(__file__).resolve().parent.parent
_TR = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
               ["a", "b", "v", "g", "d", "e", "e", "zh", "z", "i", "y", "k", "l", "m", "n", "o", "p", "r", "s", "t", "u", "f",
                "h", "ts", "ch", "sh", "sch", "", "y", "", "e", "yu", "ya"]))


def _path() -> Path:
    p = storage.DATA_DIR / "team.yaml"
    return p if p.exists() else ROOT / "data" / "team.yaml"


def load() -> dict:
    try:
        d = yaml.safe_load(_path().read_text(encoding="utf-8")) or {}
    except FileNotFoundError:
        d = {}
    return {"employees": d.get("employees") or {}, "employee_ids": d.get("employee_ids") or {},
            "call_titles": d.get("call_titles") or {}}


def emp_id(slug: str, team: dict | None = None) -> str:
    """Внутренний табельный ID оператора (OP-104) — для карточек и сверки с HR/CRM; пусто, если не задан."""
    return (team or load())["employee_ids"].get(slug, "")


def emp_name(slug: str, team: dict | None = None) -> str:
    return (team or load())["employees"].get(slug) or slug


def slugify(name: str) -> str:
    s = "".join(_TR.get(ch, ch) for ch in name.strip().lower())
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s.split("_")[0] if s else "employee"  # папка по фамилии: «Петров Иван» -> petrov


def add_employee(full_name: str) -> str:
    """-> папка сотрудника. Если такое имя уже есть — та же папка; если папка занята другим человеком — с суффиксом."""
    team = load()
    for slug, name in team["employees"].items():
        if name.strip().lower() == full_name.strip().lower():
            return slug
    base = slugify(full_name)
    slug, k = base, 2
    while slug in team["employees"]:
        slug, k = f"{base}{k}", k + 1
    team["employees"][slug] = full_name.strip()
    nums = [int(v.split("-")[1]) for v in team["employee_ids"].values() if str(v).startswith("OP-") and v.split("-")[1].isdigit()]
    team["employee_ids"][slug] = f"OP-{max(nums + [100]) + 4}"
    p = storage.DATA_DIR / "team.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("# Сотрудники группы: папка с записями -> имя на экране.\n"
                 + yaml.safe_dump(team, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return slug


def _mmss(t) -> str:
    return "" if t is None else f"{int(t // 60)}:{int(t % 60):02d}"


def call_when(call: dict, team: dict | None = None) -> str:
    """«24.11 10:04» из имени файла 2026-11-24_1004_…, иначе — название звонка из справочника или имя файла."""
    t = (team or load())["call_titles"].get(call["id"])
    if t:
        return t
    stem = call["id"].split("/", 1)[-1]
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})_(\d{2})(\d{2})", stem)
    return f"{m.group(3)}.{m.group(2)}.{m.group(1)} {m.group(4)}:{m.group(5)}" if m else stem.strip()


def record_name(call: dict, team: dict | None = None) -> str:
    """Имя записи в стиле АТС колл-центров (Asterisk / FreePBX: поля через дефис — дата YYYYMMDD, время HHMMSS,
    уникальный ID звонка; номер агента добавляют в имя): OP112-20261128-142600-s14. Номеров телефонов и направления
    звонка в данных нет — не выдумываем. Без даты в имени файла — по ID сотрудника и имени файла."""
    team = team or load()
    agent = emp_id(call["employee"], team).replace("-", "") or call["employee"].upper()
    stem = call["id"].split("/", 1)[-1].strip()
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})_(\d{2})(\d{2})_?(.*)", stem)
    if m:
        uid = re.sub(r"[^\w]+", "", m.group(6)) or "0"
        return f"{agent}-{m.group(1)}{m.group(2)}{m.group(3)}-{m.group(4)}{m.group(5)}00-{uid}"
    rest = re.sub(r"[^\w]+", "_", stem).strip("_")
    return f"{agent}-{rest}"


def call_label(call: dict, team: dict | None = None, with_emp: bool = False) -> str:
    team = team or load()
    parts = ([emp_name(call["employee"], team)] if with_emp else []) + [call_when(call, team)]
    if call.get("duration"):
        parts.append(_mmss(call["duration"]))
    return " · ".join(parts)
