"""Обратная связь сотруднику без модели: «что тренировать», сильные стороны и текст сводки за период.
Общая логика для интерфейса (app/ui.py) и API (app/api.py) — один источник, одинаковый текст."""
from __future__ import annotations

from app import storage
from app import team as teamdir

# Замечания, которые проверяются чтением цитаты, без прослушивания (неполное резюме, обращение по имени, приветствие)
TEXT_ONLY = {"summary", "client_name", "greeting"}


def mmss(t: float | None) -> str:
    return "—" if t is None else f"{int(t // 60):02d}:{int(t % 60):02d}"


def plural(n: int, one: str, few: str, many: str) -> str:
    n = abs(n) % 100
    return many if 11 <= n <= 14 else one if n % 10 == 1 else few if 2 <= n % 10 <= 4 else many


def needs_listening(c: dict) -> bool:
    act = storage.active_findings(c)
    return bool(act) and not all(f["severity"] == "minor" and f["criterion"] in TEXT_ONLY for f in act)


def train_stats(calls: list[dict], only_confirmed: bool = False) -> list[tuple[str, dict]]:
    """Пункт -> в скольких звонках нарушен (+ примеры), самые частые сверху. Только действующие замечания."""
    stat: dict[str, dict] = {}
    for c in calls:
        fs = [f for f in storage.active_findings(c) if not only_confirmed or f["status"] in ("confirmed", "edited")]
        for crit in sorted({f["criterion"] for f in fs}):
            f = next(x for x in fs if x["criterion"] == crit)
            s = stat.setdefault(crit, {"n": 0, "crit": 0, "examples": [], "pending": 0})
            s["n"] += 1
            s["crit"] += f["severity"] == "critical"
            s["pending"] += f["status"] == "pending"
            s["examples"].append((c, f))
    return sorted(stat.items(), key=lambda kv: (-kv[1]["n"], -kv[1]["crit"]))


def strengths(calls: list[dict], checklist: dict) -> list[str]:
    """Пункты, применимые хотя бы в половине звонков и ни разу не нарушенные."""
    out = []
    for i in checklist["items"]:
        if i.get("kind", "check") not in ("check", "pair"):
            continue
        app_ = [c for c in calls if i["id"] not in (c.get("na") or [])]
        if app_ and len(app_) * 2 >= len(calls) and not any(
                f["criterion"] == i["id"] for c in app_ for f in storage.active_findings(c)):
            out.append(i["title"])
    return out


def feedback_text(emp: str, calls: list[dict], period: str, checklist: dict, only_confirmed: bool = False) -> str:
    """Короткий текст сотруднику: что получается, три частые ошибки (частота, пример с таймкодом, как сказать лучше)."""
    team = teamdir.load()
    name = teamdir.emp_name(emp, team)
    items = {i["id"]: i for i in checklist["items"]}
    first = name.split()[1] if len(name.split()) > 1 else name
    lines = [f"{first}, добрый день! Разбор ваших звонков {period} ({len(calls)} {plural(len(calls), 'звонок', 'звонка', 'звонков')}).", ""]
    good = strengths(calls, checklist)[:4]
    if good:
        lines += ["Что получается хорошо: " + ", ".join(g.lower() for g in good) + ".", ""]
    stats = train_stats(calls, only_confirmed)[:3]
    if not stats:
        lines.append("Замечаний нет — так держать.")
        return "\n".join(lines)
    lines.append("Над чем поработать:")
    for k, (crit, s) in enumerate(stats, 1):
        it = items.get(crit, {})
        lines.append(f"{k}. {it.get('title', crit)} — в {s['n']} из {len(calls)} {plural(len(calls), 'звонка', 'звонков', 'звонков')}."
                     + (f" {it['fail_hint']}" if it.get("fail_hint") else ""))
        c, f = s["examples"][0]
        better = {a["finding_id"]: a["better_phrase"] for a in (c.get("coaching") or {}).get("action_items", [])}.get(f["id"])
        lines.append(f"   Пример: запись {teamdir.record_name(c, team)}"
                     + (f", {mmss(f['t_start'])}" if f.get("t_start") is not None else "") + f" — {f['why']}.")
        if better:
            lines.append(f"   Как сказать лучше: «{better}»")
    if not only_confirmed and any(s["pending"] for _, s in stats):
        lines += ["", "(Часть замечаний ещё не проверена руководителем.)"]
    return "\n".join(lines)
