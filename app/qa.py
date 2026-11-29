"""Агент контроля качества: диалог -> оценки по чек-листу с доказательствами-ссылками на реплики.

Режимы (нужны, чтобы на защите показать «с чем сравнивали»):
  rules    — бейзлайн на ключевых словах (как делают без LLM)
  simple   — один промпт «оцени по чек-листу» без определений и доказательств
  evidence — наш агент: точные определения в неизменном system-промпте (KV-кэш префикса),
             модель возвращает номер реплики-доказательства, цитату подставляет код (выдумать нельзя)
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from app.dialog import format_dialog, format_numbered, parse_dialog, speaker_text
from app.llm import LLM

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHECKLIST = ROOT / "checklists" / "default.yaml"
MODES = ("rules", "simple", "evidence", "hybrid")
FLAG_SPEAKER, CHECK_SPEAKER = "client", "operator"


def load_checklist(path: str | Path = DEFAULT_CHECKLIST) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class ItemResult:
    id: str
    title: str
    kind: str
    value: bool | None  # None — модель так и не оценила пункт
    evidence: str = ""  # дословный текст реплик, подставленный кодом
    turns: list[int] = field(default_factory=list)  # 1-based номера реплик
    why: str = ""
    role_mismatch: bool = False


@dataclass
class QAResult:
    mode: str
    items: list[ItemResult]
    score: float
    seconds: float
    summary: str = ""
    recommendations: list[str] = field(default_factory=list)
    diag: dict = field(default_factory=dict)  # missing_items, invalid_turn_refs, role_mismatch, completion_tokens, calls

    def values(self) -> dict[str, bool | None]:
        return {i.id: i.value for i in self.items}

    def flag(self, item_id: str) -> bool:
        return any(i.id == item_id and i.value for i in self.items)

    def failed(self) -> list[ItemResult]:
        return [i for i in self.items if (i.kind == "check" and i.value is False) or (i.kind == "flag" and i.value)]

    def to_dict(self) -> dict:
        return asdict(self)


def compute_score(values: dict[str, bool | None], checklist: dict) -> float:
    """Детерминированная оценка 0-10 по весам. Неоценённые (None) пункты исключаются из расчёта."""
    checks = [i for i in checklist["items"] if i.get("kind", "check") == "check" and values.get(i["id"]) is not None]
    total = sum(i.get("weight", 1) for i in checks)
    got = sum(i.get("weight", 1) for i in checks if values[i["id"]])
    score = 10 * got / total if total else 0.0
    if any(i.get("critical") and values[i["id"]] is False for i in checks):
        score = min(score, 3.0)
    return round(score, 1)


# ---------- rules ----------

def _rule_value(item: dict, turns: list[dict]) -> bool:
    rule = item.get("rule")
    if not rule:
        return item.get("kind", "check") == "check"  # нет правила: check «выполнен», flag «не сработал»
    text = speaker_text(turns, rule.get("speaker", "operator")).lower()
    if "any" in rule:
        return any(k.lower() in text for k in rule["any"])
    if "none" in rule:
        return not any(k.lower() in text for k in rule["none"])
    return True


def _evaluate_rules(turns, checklist, meta):
    return [ItemResult(i["id"], i["title"], i.get("kind", "check"), _rule_value(i, turns)) for i in checklist["items"]], {}


# ---------- simple (бейзлайн) ----------

SYSTEM_SIMPLE = "Ты эксперт отдела контроля качества колл-центра интернет-провайдера. Отвечаешь строго в формате JSON."


def _prompt_simple(dialog: str, checklist: dict) -> str:
    items = "\n".join(f"- {i['id']}: {i['title']}" for i in checklist["items"])
    keys = ", ".join(f'"{i["id"]}": true/false' for i in checklist["items"])
    return f"""Оцени диалог оператора с клиентом по чек-листу (true — выполнено / присутствует).

Чек-лист:
{items}

Верни ТОЛЬКО JSON: {{{keys}}}

Диалог:
{dialog}"""


def _as_bool(v) -> bool | None:
    if isinstance(v, dict):
        v = v.get("ok", v.get("value"))
    if v is None:
        return None
    if isinstance(v, str):
        return v.strip().lower() in ("true", "да", "yes", "1")
    return bool(v)


def _evaluate_simple(turns, checklist, llm: LLM, meta):
    data = llm.chat_json(_prompt_simple(format_dialog(turns), checklist), system=SYSTEM_SIMPLE, meta=meta)
    return [ItemResult(i["id"], i["title"], i.get("kind", "check"), _as_bool(data.get(i["id"])))
            for i in checklist["items"]], {}


# ---------- evidence (наше решение) ----------

@lru_cache(maxsize=8)
def _system_evidence_cached(checklist_yaml: str) -> str:
    checklist = yaml.safe_load(checklist_yaml)
    checks = "\n".join(f"- {i['id']} ({i['title']}): {i['definition'].strip()}"
                       for i in checklist["items"] if i.get("kind", "check") == "check")
    flags = "\n".join(f"- {i['id']} ({i['title']}): {i['definition'].strip()}"
                      for i in checklist["items"] if i.get("kind", "check") == "flag")
    ids = ", ".join(i["id"] for i in checklist["items"])
    return f"""Ты эксперт отдела контроля качества колл-центра интернет-провайдера.

Пользователь присылает диалог оператора с клиентом, реплики пронумерованы: [1], [2], …
Оцени диалог строго по определениям критериев. Оценивай каждый критерий НЕЗАВИСИМО от остальных:
грубость оператора — это только пункт polite; она не означает, что он не идентифицировал клиента,
не задал вопрос или сообщил неверную информацию.

Критерии работы оператора (1 — оператор выполнил требование):
{checks}

Сигналы со стороны клиента (1 — сигнал присутствует):
{flags}

Формат ответа — РОВНО одна строка на критерий, без JSON и без текста вне строк:
<id> <1 или 0> <номера реплик-доказательств через запятую или -> <пояснение>
- 1 — оператор выполнил требование / сигнал клиента присутствует; 0 — нет.
- Номера реплик: где видно выполнение, нарушение или сигнал; для противоречия — обе реплики; «-», если такой реплики нет.
- Пояснение (до 8 слов) пиши ТОЛЬКО при 0 у критерия оператора и при 1 у сигнала клиента.

Пример (значения условные):
greeting 1 1
polite 0 5 пренебрежительный тон
accurate_info 0 3,7 разные сроки восстановления
churn_risk 0 -

Строки в порядке: {ids}."""


def system_evidence(checklist: dict) -> str:
    return _system_evidence_cached(yaml.safe_dump(checklist, allow_unicode=True, sort_keys=True))


def _norm_refs(t, n_turns: int) -> tuple[list[int], bool]:
    """-> (валидные 1-based номера, был ли невалидный номер)."""
    if t is None:
        return [], False
    raw = t if isinstance(t, list) else [t]
    good, bad = [], False
    for x in raw:
        try:
            k = int(str(x).strip("[] "))
        except (TypeError, ValueError):
            bad = True
            continue
        if 1 <= k <= n_turns:
            good.append(k) if k not in good else None
        else:
            bad = True
    return good, bad


_LINE = re.compile(r"^[\s\-*•]*([a-z_]+)\s*[:|]?\s+(1|0|да|нет|true|false)\b\s*[:|]?\s*([\d,\s]+|-|null|нет)?\s*[:|—-]?\s*(.*)$", re.I)


def parse_lines(text: str) -> dict[str, dict]:
    """'polite 0 5,7 грубый тон' -> {"polite": {"ok": False, "t": [5, 7], "why": "грубый тон"}}"""
    out = {}
    for line in text.splitlines():
        m = _LINE.match(line.strip().strip("`"))
        if not m:
            continue
        iid, ok, refs, why = m.groups()
        refs = (refs or "").strip()
        out[iid.lower()] = {
            "ok": ok.lower() in ("1", "да", "true"),
            "t": [x for x in re.split(r"[,\s]+", refs) if x.isdigit()] if refs and refs[0].isdigit() else None,
            "why": why.strip(),
        }
    return out


def _parse_items(raw_items: dict, checklist: dict, turns: list[dict], diag: dict) -> dict[str, ItemResult]:
    out = {}
    for i in checklist["items"]:
        v = raw_items.get(i["id"])
        if v is None or _as_bool(v) is None:
            continue
        kind = i.get("kind", "check")
        refs, bad = (_norm_refs(v.get("t"), len(turns)) if isinstance(v, dict) else ([], False))
        if bad:
            diag["invalid_turn_refs"] = diag.get("invalid_turn_refs", 0) + 1
            log.info("invalid_turn_ref: %s -> %r", i["id"], v.get("t"))
        expected = FLAG_SPEAKER if kind == "flag" else CHECK_SPEAKER
        mismatch = bool(refs) and all(turns[k - 1]["role"] != expected for k in refs)
        if mismatch:
            diag["role_mismatch"] = diag.get("role_mismatch", 0) + 1
        out[i["id"]] = ItemResult(
            i["id"], i["title"], kind, _as_bool(v),
            evidence=" / ".join(turns[k - 1]["text"] for k in refs),
            turns=refs,
            why=str(v.get("why", "")) if isinstance(v, dict) else "",
            role_mismatch=mismatch,
        )
    return out


def _evaluate_evidence(turns, checklist, llm: LLM, meta):
    system, dialog, diag = system_evidence(checklist), format_numbered(turns), {}
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": dialog}]
    raw = llm.chat(msgs, max_tokens=400, meta=meta)
    got = _parse_items(parse_lines(raw), checklist, turns, diag)
    missing = [i for i in checklist["items"] if i["id"] not in got]
    if missing:  # точечный повтор только по пропущенным пунктам; system тот же -> кэш префикса
        ids = ", ".join(i["id"] for i in missing)
        log.info("retry missing: %s; raw=%r", ids, raw[:300])
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": f"{dialog}\n\nОцени ТОЛЬКО критерии: {ids}."}]
        got.update(_parse_items(parse_lines(llm.chat(msgs, max_tokens=200, meta=meta)), checklist, turns, diag))
    items = []
    for i in checklist["items"]:
        if i["id"] in got:
            items.append(got[i["id"]])
        else:
            diag.setdefault("missing_items", []).append(i["id"])
            items.append(ItemResult(i["id"], i["title"], i.get("kind", "check"), None))
    return items, diag


def _apply_rule_veto(items: list[ItemResult], turns: list[dict], checklist: dict, diag: dict) -> None:
    """Для пунктов с rule_veto: если ключевых слов нет вовсе — нарушение, даже если модель сказала «выполнено»."""
    by_id = {i["id"]: i for i in checklist["items"]}
    for it in items:
        spec = by_id[it.id]
        if spec.get("rule_veto") and it.value is not False and not _rule_value(spec, turns):
            it.value, it.why = False, (it.why or "нет обязательной фразы (правило)")
            diag["vetoed"] = diag.get("vetoed", []) + [it.id]


# ---------- коучинг (отдельный ленивый вызов) ----------

def generate_coaching(turns: list[dict], result: QAResult, llm: LLM | None = None) -> QAResult:
    llm = llm or LLM()
    failed = result.failed()
    issues = "\n".join(f"- {i.title}" + (f" (реплика {', '.join(map(str, i.turns))})" if i.turns else "")
                       + (f": {i.why}" if i.why else "") for i in failed) or "- нарушений не найдено"
    meta = {}
    data = llm.chat_json(
        f"""Диалог:
{format_numbered(turns)}

Найденные проблемы:
{issues}

Верни ТОЛЬКО JSON: {{"summary": "<1-2 предложения о сути разговора и его исходе>",
"recommendations": ["<до 3 конкретных советов оператору; можно с примером лучшей фразы>"]}}""",
        system="Ты наставник операторов колл-центра интернет-провайдера. Пиши кратко и по делу. Отвечаешь строго в формате JSON.",
        max_tokens=500, meta=meta)
    result.summary = str(data.get("summary", ""))
    result.recommendations = [str(r) for r in data.get("recommendations", [])][:3]
    result.diag["coaching_tokens"] = meta.get("completion_tokens", 0)
    return result


def needs_coaching(result: QAResult, threshold: float = 7.0) -> bool:
    return result.score < threshold or result.flag("churn_risk")


# ---------- точка входа ----------

def evaluate(dialog, checklist: dict | None = None, mode: str = "evidence", llm: LLM | None = None,
             include_coaching: bool = False) -> QAResult:
    checklist = checklist or load_checklist()
    turns = parse_dialog(dialog)
    llm = llm if mode == "rules" else (llm or LLM())
    t0, meta = time.time(), {}
    if mode == "rules":
        items, diag = _evaluate_rules(turns, checklist, meta)
    elif mode == "simple":
        items, diag = _evaluate_simple(turns, checklist, llm, meta)
    elif mode == "evidence":
        items, diag = _evaluate_evidence(turns, checklist, llm, meta)
    elif mode == "hybrid":
        items, diag = _evaluate_evidence(turns, checklist, llm, meta)
        _apply_rule_veto(items, turns, checklist, diag)
    else:
        raise ValueError(f"неизвестный режим {mode}, доступны {MODES}")
    diag.update(completion_tokens=meta.get("completion_tokens", 0), calls=meta.get("calls", 0))
    values = {i.id: i.value for i in items}
    res = QAResult(mode, items, compute_score(values, checklist), round(time.time() - t0, 2), diag=diag)
    if include_coaching and mode != "rules":
        generate_coaching(turns, res, llm)
        res.seconds = round(time.time() - t0, 2)
    return res


if __name__ == "__main__":
    import sys

    text = open(sys.argv[1], encoding="utf-8").read() if len(sys.argv) > 1 else sys.stdin.read()
    res = evaluate(text, include_coaching=True)
    for it in res.items:
        mark = "⚑" if it.kind == "flag" else {True: "✓", False: "✗", None: "?"}[it.value]
        ref = f" [{', '.join(map(str, it.turns))}]" if it.turns else ""
        print(f"{mark} {it.title}: {it.value}{ref} {it.why}  «{it.evidence}»" if it.evidence else
              f"{mark} {it.title}: {it.value} {it.why}")
    print(f"\nОценка: {res.score}/10  ({res.seconds}s)  diag={res.diag}\n{res.summary}")
    for r in res.recommendations:
        print(f"  • {r}")
