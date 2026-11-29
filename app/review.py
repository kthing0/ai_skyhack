"""Разбор звонка отдела продаж: чек-лист (+na, критичность, тарифы, калибровка) + детектор «вопрос → ответ» + коучинг.

Три вызова модели (каждый — короткий построчный формат, цитаты подставляет код по номерам реплик):
  1. assess()        — пункты чек-листа: <id> <1|0|na> <реплики|-> <пояснение>
  2. detect_pairs()  — вопросы клиента: <q> | <a|-> | <money|terms|other> | <суть>
  3. coach()         — выжимка 3–5 строк, удачные моменты, «как сказать лучше» (JSON)
Критичность пар («поздно» / «без ответа») считается детерминированно в коде, а не моделью.
"""
from __future__ import annotations

import logging
import re
import time
from functools import lru_cache
from pathlib import Path

import yaml

from app.dialog import format_numbered
from app.llm import LLM
from app.qa import _norm_refs, _rule_value

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent
SALES_CHECKLIST = ROOT / "checklists" / "sales.yaml"
TARIFFS = ROOT / "data" / "skynet_tariffs.yaml"
WEIGHT = {"critical": 2, "minor": 1}

LATE_TURNS, LATE_SEC = 3, 20.0
CLOSE_WORDS = ("заявк", "оформ", "записыва", "техник", "мастер", "подключаем", "подключим")


def load_checklist(path: str | Path = SALES_CHECKLIST) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------- справочник тарифов ----------

ASSUMPTIONS = ROOT / "data" / "training_assumptions.yaml"


@lru_cache(maxsize=4)
def _tariffs_cached(path: str, mtime: float, amtime: float) -> tuple[str, dict | None]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if data.get("status") == "unavailable":
        return "", None
    lines = []
    for t in data.get("tariffs") or []:
        if "Выборг" in str(t.get("name")):
            continue  # демо — квартиры СПб
        promo = t.get("promo") or {}
        s = f"- {t.get('name')}: до {t.get('speed_mbps')} Мбит/с"
        if promo.get("activation_payment"):
            s += f"; АКЦИЯ: разовый платёж {promo['activation_payment']} ₽ за {(promo.get('duration') or '').split(';')[0]}"
            s += ", только новым абонентам по списку адресов"
        elif t.get("price_month"):
            s += f"; {t['price_month']} ₽/мес"
        subs = t.get("subscriptions") or []
        if subs:
            s += "; абонементы " + ", ".join(f"{x['days']} дн. по {x['price_month']} ₽/мес" for x in subs)
        if t.get("connection_fee") is not None:
            s += f"; подключение {t['connection_fee']} ₽"
        if t.get("price_after_promo") is None and promo:
            s += "; цена после акции на сайте НЕ указана"
        lines.append(s)
    for e in data.get("equipment") or []:
        if "карточка" in str(e.get("name")):
            continue  # ссылка на сайте ведёт на 404
        parts = [p for p in (f"покупка {e['buy_price']} ₽" if e.get("buy_price") else "",
                             f"аренда {e['rent_month']} ₽/мес" if e.get("rent_month") else "",
                             f"рассрочка {e['installment']}" if e.get("installment") else "",
                             f"порты до {e['max_wired_mbps']} Мбит/с" if e.get("max_wired_mbps") else "") if p]
        lines.append(f"- Оборудование «{e.get('name')}»: {', '.join(parts)}")
    ap = Path(path).with_name("training_assumptions.yaml")
    if ap.exists():
        a = yaml.safe_load(ap.read_text(encoding="utf-8")) or {}
        for x in a.get("after_promo") or []:
            lines.append(f"- [учебное допущение] после акции «{x['promo']}» — тариф {x['assumed_next']}, "
                         f"{x['assumed_price_month']} ₽/мес")
    ref = {"url": "https://skynet.ru/internet/tarify/", "fetched_at": str(data.get("fetched_at", ""))}
    return "\n".join(lines), ref


def tariffs_digest(path: Path = TARIFFS) -> tuple[str, dict | None]:
    if not path.exists():
        return "", None
    ap = path.with_name("training_assumptions.yaml")
    return _tariffs_cached(str(path), path.stat().st_mtime, ap.stat().st_mtime if ap.exists() else 0.0)


# ---------- релевантные тарифы: поиск в коде, а не глазами модели ----------

_LOOKALIKE = str.maketrans({"т": "t", "м": "m", "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "к": "k", "в": "b",
                            "н": "h", "у": "y"})


def _norm(text: str) -> str:
    """'Т-500' == 'T 500' == 't500'; 'СкайНэт'/'Скайнет'/'SkyNet' -> 'skynet'."""
    t = text.lower().replace("ё", "е")
    t = re.sub(r"скайн[эе]т|sky\s*net", "skynet", t)
    t = t.translate(_LOOKALIKE)
    return re.sub(r"[\s\-–—_«»\"'.]", "", t)


_SPEED = re.compile(r"(\d{2,4})\s*(?:мбит|мегабит|мб/с|мбит/с)|гигабит|сотк|сотня", re.I)


@lru_cache(maxsize=4)
def _tariff_data(path: str, mtime: float, amtime: float) -> tuple[list, list, list, str]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    ap = Path(path).with_name("training_assumptions.yaml")
    assum = (yaml.safe_load(ap.read_text(encoding="utf-8")) or {}).get("after_promo") or [] if ap.exists() else []
    tariffs = [t for t in data.get("tariffs") or [] if "Выборг" not in str(t.get("name"))]
    equipment = [e for e in data.get("equipment") or [] if "карточка" not in str(e.get("name"))]
    return tariffs, equipment, assum, str(data.get("fetched_at", ""))


def _tariff_line(t: dict, assum: list) -> str:
    promo = t.get("promo") or {}
    s = f"- {t.get('name')}: до {t.get('speed_mbps')} Мбит/с"
    if promo.get("activation_payment"):
        s += (f"; АКЦИЯ: разовый платёж {promo['activation_payment']} ₽ за {(promo.get('duration') or '').split(' (')[0].split(';')[0]}, "
              f"только новым абонентам по списку адресов")
    elif t.get("price_month"):
        s += f"; {t['price_month']} ₽/мес"
    subs = t.get("subscriptions") or []
    if subs:
        s += "; абонементы " + ", ".join(f"{x['days']} дн. по {x['price_month']} ₽/мес" for x in subs)
    if t.get("connection_fee") is not None:
        s += f"; подключение {t['connection_fee']} ₽"
    a = next((x for x in assum if x["promo"] == t.get("name")), None)
    if a:
        s += f"; после акции — {a['assumed_next']} [{a.get('source', 'учебное допущение')}; на сайте не указано]"
    elif promo and t.get("price_after_promo") is None:
        s += "; цена после акции на сайте НЕ указана"
    return s


def relevant_tariffs(turns: list[dict], path: Path = TARIFFS, limit: int = 6) -> tuple[str, list[dict]]:
    """Код находит в диалоге упомянутые тарифы, скорости и оборудование и отдаёт модели только 2–6 строк справочника.
    -> (текст для промпта, список найденных записей со source_url)."""
    if not path.exists():
        return "", []
    ap = path.with_name("training_assumptions.yaml")
    tariffs, equipment, assum, fetched = _tariff_data(str(path), path.stat().st_mtime, ap.stat().st_mtime if ap.exists() else 0.0)
    text = " ".join(t["text"] for t in turns)
    # ASR пишет названия как слышит: «ТИ-400» -> T-400, «QD»/«куди» -> Cudy, «хочу скай…» -> Хочу СкайНэт
    text = re.sub(r"\b(?:ти|тэ|т|t)\s*-?\s*(100|250|400|500|800|1000)\b", r"T-\1", text, flags=re.I)
    text = re.sub(r"\b(?:qd|куди|кьюди|cudi)\b", "Cudy", text, flags=re.I)
    text = re.sub(r"хочу\s+(?:sky|скай)\w*(?:\s+нэт|\s+нет)?", "Хочу СкайНэт", text, flags=re.I)
    norm = _norm(text)
    speeds = set()
    for m in _SPEED.finditer(text):
        g = m.group(0).lower()
        speeds.add(1000 if g.startswith("гигабит") else 100 if g.startswith(("сотк", "сотня")) else int(m.group(1)))
    by_name = [t for t in tariffs if _norm(str(t.get("name"))) in norm
               or (str(t.get("name")).startswith("Хочу") and _norm(str(t["name"])).replace("xoчy", "") in norm)]
    promo_talk = "акци" in text.lower() or "хочу" in text.lower()
    by_speed = [t for t in tariffs if t.get("speed_mbps") in speeds and (bool(t.get("promo")) == promo_talk or not promo_talk)]
    found: list[dict] = []
    for t in by_name + by_speed:
        if t not in found:
            found.append(t)
    found = found[:limit]
    if "кантри" in text.lower() or "частн" in text.lower():
        found += [t for t in tariffs if "Кантри" in str(t.get("name")) and t not in found][:2]
    eq = [e for e in equipment if any(w and w in norm for w in [_norm(x) for x in re.findall(r"[A-Za-z]{3,}\w*", str(e.get("name")))])]
    lines = [_tariff_line(t, assum) for t in found]
    for e in eq[:3]:
        parts = [p for p in (f"покупка {e['buy_price']} ₽" if e.get("buy_price") else "",
                             f"аренда {e['rent_month']} ₽/мес" if e.get("rent_month") else "",
                             f"порты до {e['max_wired_mbps']} Мбит/с" if e.get("max_wired_mbps") else "") if p]
        lines.append(f"- Оборудование «{e.get('name')}»: {', '.join(parts)}")
    if not lines:  # ничего не нашли — короткий список названий, чтобы модель не выдумывала
        lines = ["- В звонке не найдено названий тарифов SkyNet. Тарифы на сайте: " +
                 ", ".join(str(t.get("name")) for t in tariffs) + ". Проверяй только внутренние противоречия."]
    refs = [{"name": x.get("name"), "url": x.get("source_url"), "fetched_at": str(x.get("fetched_at", fetched)),
             "assumption": any(a["promo"] == x.get("name") for a in assum)} for x in found + eq[:3]]
    return "\n".join(lines), refs


# ---------- 1. чек-лист ----------

def build_system(checklist: dict, digest: str = "", precedents: dict[str, list] | None = None) -> str:
    checks = [i for i in checklist["items"] if i.get("kind", "check") == "check"]
    flags = [i for i in checklist["items"] if i.get("kind") == "flag"]
    fmt = lambda i: f"- {i['id']} ({i['title']}{'; можно na' if i.get('na_allowed') else ''}): {i['definition'].strip()}"
    ids = ", ".join(i["id"] for i in checks + flags)
    parts = [f"""Ты эксперт по качеству продаж интернет-провайдера SkyNet. Разбираешь звонок клиента со специалистом отдела продаж.
Реплики пронумерованы [1], [2], … Оценивай каждый пункт строго по определению и НЕЗАВИСИМО от остальных.

Пункты работы специалиста (1 — выполнено, 0 — нет, na — не применимо, только где разрешено):
{chr(10).join(fmt(i) for i in checks)}

Сигналы со стороны клиента (1 — сигнал есть, 0 — нет):
{chr(10).join(fmt(i) for i in flags)}"""]
    if digest:
        parts.append(f"СПРАВОЧНИК skynet.ru по тарифам и оборудованию, которые упоминаются в звонке (это НЕ слова специалиста — только для сверки названных им цен и условий):\n{digest}")
    if precedents:
        lines = []
        for crit, cases in precedents.items():
            for c in cases:
                quote = " / ".join(c.get("turn_texts", []))[:220]
                lines.append(f"- {crit}: {quote} — руководитель снял замечание: {c.get('manager_comment') or c.get('original_why')}")
        if lines:
            parts.append("Калибровка руководителя — похожие случаи НЕ считать нарушением:\n" + "\n".join(lines))
    parts.append(f"""Формат ответа — РОВНО одна строка на пункт, без JSON и без текста вне строк:
<id> <1|0|na> <номера реплик через запятую или -> <пояснение: не более 6 слов, без вводных слов>
- Номера реплик: где видно выполнение, нарушение или сигнал; для противоречия — обе реплики; «-», если реплики нет.
- Пояснение пиши ТОЛЬКО при 0 у пункта специалиста и при 1 у сигнала клиента.

Пример (значения условные):
greeting 1 1
address 0 - адрес не уточнён
objections na -
accurate_info 0 6,12 разные цены тарифа
no_order 1 15 ушёл подумать

Строки в порядке: {ids}.""")
    return "\n\n".join(parts)


_LINE = re.compile(r"^[\s\-*•]*([a-z_]+)\s*[:|]?\s+(1|0|na|n/a|н/п|да|нет|true|false)\b\s*[:|]?\s*([\d,\s]+|-|null|нет)?"
                   r"\s*[:|—-]?\s*(.*)$", re.I)


def parse_review_lines(text: str) -> dict[str, dict]:
    out = {}
    for line in text.splitlines():
        m = _LINE.match(line.strip().strip("`"))
        if not m:
            continue
        iid, v, refs, why = m.groups()
        v = v.lower()
        refs = (refs or "").strip()
        out[iid.lower()] = {
            "v": "na" if v in ("na", "n/a", "н/п") else v in ("1", "да", "true"),
            "t": [x for x in re.split(r"[,\s]+", refs) if x.isdigit()] if refs and refs[0].isdigit() else None,
            "why": why.strip().lstrip(">»-–— ").strip(),
        }
    return out


def _collect(raw: dict, checklist: dict, turns: list[dict], diag: dict, got: dict) -> None:
    for i in checklist["items"]:
        if i.get("kind", "check") not in ("check", "flag") or i["id"] in got or i["id"] not in raw:
            continue
        r = raw[i["id"]]
        if r["v"] == "na" and not i.get("na_allowed"):
            continue  # na там, где нельзя — считаем пропуском, будет повтор
        refs, bad = _norm_refs(r["t"], len(turns))
        if bad:
            diag["invalid_turn_refs"] = diag.get("invalid_turn_refs", 0) + 1
        got[i["id"]] = {"value": r["v"], "refs": refs, "why": r["why"]}


GROUP_MAX = 8  # больше пунктов за раз модель 9B держит плохо (проверено на чек-листе ментора из 15 пунктов)


def _groups(checklist: dict) -> list[dict]:
    items = [i for i in checklist["items"] if i.get("kind", "check") in ("check", "flag")]
    if len(items) <= GROUP_MAX + 1:
        return [checklist]
    crit = [i for i in items if i.get("kind", "check") == "check" and i.get("severity") == "critical"]
    rest = [i for i in items if i not in crit]
    return [{**checklist, "items": g} for g in (crit, rest) if g]


def assess(turns: list[dict], checklist: dict, llm: LLM, precedents: dict | None = None, meta: dict | None = None,
           use_tariffs: bool = True, veto: bool = True) -> tuple[dict[str, dict], dict]:
    """-> ({id: {"value": True|False|"na"|None, "refs": [...], "why": str}}, diag)."""
    digest, trefs = relevant_tariffs(turns) if use_tariffs and checklist.get("knowledge") == "tariffs" else ("", [])
    dialog, diag, got = format_numbered(turns), {"tariff_refs": trefs}, {}
    groups = _groups(checklist)
    diag["assess_calls"] = len(groups)
    for g in groups:
        uses = any(i.get("uses_tariffs") for i in g["items"]) or len(groups) == 1
        system = build_system(g, digest if uses else "", precedents)
        raw = llm.chat([{"role": "system", "content": system}, {"role": "user", "content": dialog}], max_tokens=400, meta=meta)
        _collect(parse_review_lines(raw), g, turns, diag, got)
        missing = [i["id"] for i in g["items"] if i["id"] not in got]
        if missing:
            log.info("retry missing %s; raw=%r", missing, raw[:300])
            raw2 = llm.chat([{"role": "system", "content": system},
                             {"role": "user", "content": f"{dialog}\n\nОцени ТОЛЬКО пункты: {', '.join(missing)}."}],
                            max_tokens=250, meta=meta)
            _collect(parse_review_lines(raw2), g, turns, diag, got)
    for i in checklist["items"]:
        if i.get("kind", "check") not in ("check", "flag"):
            continue
        if i["id"] not in got:
            diag.setdefault("missing_items", []).append(i["id"])
            got[i["id"]] = {"value": None, "refs": [], "why": ""}
        if veto and i.get("rule_veto") and got[i["id"]]["value"] is True and not _rule_value(i, turns):
            got[i["id"]].update(value=False, why=got[i["id"]]["why"] or "нет обязательной фразы (правило)")
            diag.setdefault("vetoed", []).append(i["id"])
    if got.get("manner", {}).get("value") is False and not manner_supported(turns, got["manner"].get("refs") or []):
        # «не реагирует на сказанное» без реплики клиента, на которую нужно было реагировать, проверить нельзя:
        # модель придумывала обоснование («не уточнил стоимость», хотя цена названа) — запись «Трактовка адреса», 28.11
        got["manner"] = {"value": True, "refs": [], "why": ""}
        diag["manner_unverified"] = True
    if got.get("objections", {}).get("value") == "na":
        checked = objection_check(turns, llm, meta)
        if checked is not None:
            got["objections"] = checked
            diag["objections_rechecked"] = checked["value"]
    return got, diag


_EMOTION_CUE = re.compile(r"недовол|плохо|ужасн|не работает|пропада|тормоз|проблем|жалоб|сколько можно|надоел|обидн|"
                          r"не понимаю|не поняла?|запутал|странно|почему", re.I)


def manner_supported(turns: list[dict], refs: list[int]) -> bool:
    """Замечание «не реагирует на сказанное» подтверждено, если среди ссылок или прямо перед указанной репликой
    специалиста есть реплика клиента с вопросом, сомнением или эмоцией — то, на что нужно было отреагировать."""
    def has_cue(k: int) -> bool:
        t = turns[k - 1]
        return t["role"] == "client" and bool(_QUESTION_CUE.search(t["text"]) or _OBJECTION_CUE.search(t["text"])
                                               or _EMOTION_CUE.search(t["text"]))
    for k in refs:
        if not 1 <= k <= len(turns):
            continue
        if turns[k - 1]["role"] == "client" and has_cue(k):
            return True
        prev = next((j for j in range(k - 1, 0, -1) if turns[j - 1]["role"] == "client"), None)
        if turns[k - 1]["role"] == "operator" and prev and has_cue(prev):
            return True
    return False


# Признаки сомнения клиента. Модель на общем чек-листе часто ставит «не применимо», хотя сомнение было
# (бенчмарк v10: recall 0,25). Код находит реплику-кандидат, модель отвечает на узкий вопрос именно о ней.
_OBJECTION_CUE = re.compile(r"дорого|дороговат|дороже|дешевле|подума|обсуди|посовету|не\s+уверен|сомнева|туго\s+с\s+деньг|накладно|"
                            r"у\s+(?:соседей|соседа|других|конкурент)|не\s+знаю,?\s+(?:стоит|надо|нужно)|не\s+буду|откаж", re.I)

OBJECTION_SYSTEM = """Ты анализируешь звонок отдела продаж интернет-провайдера. Реплики пронумерованы.
Даны пары «реплика клиента с сомнением → следующая реплика специалиста». Для каждой пары определи, что СДЕЛАЛ специалист
в этой своей реплике в ответ на сомнение. Выбери одно:
довод — объяснил ценность под задачи клиента; альтернатива — предложил вариант дешевле, абонемент, рассрочку, другой тариф;
уточнил — спросил, что именно смущает; перезвон — договорился вернуться к разговору; принял — клиент сам сделал выбор,
специалист его оформил; игнор — сменил тему, не отреагировал на сомнение; давление — торопит, грубит, «как хотите»;
отказ — сразу согласился с отказом клиента без попытки.
Выведи по строке на пару: <номер реплики клиента> | <довод|альтернатива|уточнил|перезвон|принял|игнор|давление|отказ>"""

_OBJ_LINE = re.compile(r"^\s*\[?(\d+)\]?\s*\|\s*(довод|альтернатива|уточнил|перезвон|принял|игнор|давление|отказ)", re.I)
_OBJ_HANDLED = {"довод", "альтернатива", "уточнил", "перезвон", "принял"}
# Код проверяет метку модели по самой реплике специалиста (s12 dev: «а роутер у вас есть?» модель назвала альтернативой,
# «ну ладно, думайте» — перезвоном)
_OBJ_EVIDENCE = {
    "альтернатива": re.compile(r"тариф|дешевл|абонемент|рассрочк|вариант|\d{3,}|скайн[эе]т|\b[tт]-?\d|аренд", re.I),
    "перезвон": re.compile(r"перезвон|позвон|наберу|свяж|напишу|завтра|в\s+\d{1,2}\b|отправлю", re.I),
    "уточнил": re.compile(r"\?|что\s+(?:именно|смущает)|подскажите", re.I),
    "принял": re.compile(r"оформ|запис|заявк|подключаем|отлично", re.I),
}


def _act_supported(act: str, text: str) -> bool:
    if act == "довод":
        return len(re.findall(r"\w+", text)) >= 10
    rx = _OBJ_EVIDENCE.get(act)
    return bool(rx.search(text)) if rx else False


def objection_check(turns: list[dict], llm: LLM, meta: dict | None = None) -> dict | None:
    """-> результат «Отработки возражений» по репликам с признаком сомнения; None — признаков нет (оставляем na).
    Модель классифицирует действие специалиста в следующей реплике, решение «отработал / нет» — код."""
    nxt = lambda k: next((j for j in range(k + 1, len(turns) + 1) if turns[j - 1]["role"] == "operator"), None)
    cand = {k: nxt(k) for k, t in enumerate(turns, 1) if t["role"] == "client" and _OBJECTION_CUE.search(t["text"])}
    if not cand:
        return None
    no_reply = [k for k, a in cand.items() if a is None]  # сомнение в последней реплике — специалист не ответил вовсе
    ask = {k: a for k, a in cand.items() if a is not None}
    acts: dict[int, str] = {}
    if ask:
        user = f"{format_numbered(turns)}\n\nПары: " + "; ".join(f"{k} → {a}" for k, a in ask.items())
        raw = llm.chat([{"role": "system", "content": OBJECTION_SYSTEM}, {"role": "user", "content": user}],
                       max_tokens=20 + 12 * len(ask), meta=meta)
        for line in raw.splitlines():
            m = _OBJ_LINE.match(line.strip())
            if m and int(m.group(1)) in ask:
                acts[int(m.group(1))] = m.group(2).lower()
    missed = [k for k in no_reply] + [k for k, act in acts.items()
                                      if act not in _OBJ_HANDLED or not _act_supported(act, turns[ask[k] - 1]["text"])]
    if missed:
        k = missed[0]
        what = {"игнор": "специалист сменил тему", "давление": "давление вместо ответа", "отказ": "сразу согласился с отказом"}
        why = "специалист не ответил" if k in no_reply else what.get(acts.get(k, ""), "ответ не по существу")
        return {"value": False, "refs": sorted(missed), "why": f"сомнение клиента без ответа: {why}"}
    if not acts:
        return None
    return {"value": True, "refs": sorted(ask[k] for k in acts), "why": ""}


# ---------- факты: модель называет номера реплик, решение — в коде ----------

FACTS_SYSTEM = """Ты анализируешь звонок клиента со специалистом интернет-провайдера SkyNet. Реплики пронумерованы.
Найди в диалоге факты и выведи РОВНО пять строк (номер реплики или «-», если такого нет):
PROMO <1 — специалист обсуждал акционный тариф или окончание акции, иначе 0>
AFTER_PROMO <номер реплики СПЕЦИАЛИСТА, где он впервые назвал КОНКРЕТНУЮ цену или тариф ПОСЛЕ окончания акции, или ->
AGREE <номер реплики КЛИЕНТА, где он согласился на подключение, визит мастера или продление, или ->
ADDRESS <номер реплики СПЕЦИАЛИСТА, где он спросил, назвал или переспросил адрес подключения (улица, дом), или ->
SUMMARY <номер реплики СПЕЦИАЛИСТА в конце звонка, где он перечислил итоговые условия (тариф или цена, адрес, дата визита), или ->
Цена в период акции («1300 рублей на 120 дней») — это НЕ цена после акции. «Потом перейдёте на тарифный план» без цифры — НЕ цена.

Пример ответа (значения условные):
PROMO 1
AFTER_PROMO 8
AGREE 15
ADDRESS 4
SUMMARY 21"""


def extract_facts(turns: list[dict], llm: LLM, meta: dict | None = None) -> dict:
    raw = llm.chat([{"role": "system", "content": FACTS_SYSTEM}, {"role": "user", "content": format_numbered(turns)}],
                   max_tokens=60, meta=meta)
    return parse_facts(raw, turns)


_ADDR = re.compile(r"адрес|улиц[аеиыу]?\s|проспект|\bдом\s*\d|\bд\.\s*\d|квартир[аеуы]?\s*\d"
                   # адрес «наоборот» (ответ ментора 28.11 про «Трактовку адреса»): «о первом доме по Пушкина»,
                   # «восьмой дом на Лесной», «по 52 дому по улице Тестовая»
                   r"|(?:\d+|перв|втор|трет|четв[её]рт|пят|шест|седьм|восьм|девят|десят)\w*\s+дом\w*\s+(?:по|на)\s+\w+"
                   r"|\bдом\w*\s+(?:по|на)\s+(?:улиц\w*\s+)?[А-ЯЁ]", re.I)
_PROMO_NOT_ELIGIBLE = re.compile(
    r"акци\w*\s+(?:\w+\s+){0,3}не\s+(?:действ|распростран|положен|доступн|подходит|получится)"
    r"|не\s+(?:могу|можем|получится)\s+(?:\w+\s+){0,2}по\s+акци|по\s+акци\w*[,\s]+(?:\w+[,\s]+){0,3}не\s+получится"
    r"|только\s+(?:для\s+)?(?:новы\w+|ранее\s+не)|нет\s+в\s+списке\s+(?:\w+\s+){0,2}акци", re.I)
_AFTER_PROMO_PHRASE = re.compile(
    # «После — T-400, 1700 в месяц» (тире после «после»), «а после ста двадцати дней тариф…» (числа словами, как пишет
    # распознавание речи) — до 29.11 не узнавались: правило считало цену не названной, хотя модель её нашла
    # (паспорт доверия: точность пункта 56%, все 6 ложных — одни и те же у GigaChat, Haiku, Sonnet, Opus)
    r"после\s*[—–:,-]?\s*(?:акци|окончани|\d+\s*(?:дн|месяц)|пробн|промо|[tт]\s*-?\s*\d|этого|него|чего)"
    r"|после\s+(?:[а-яё]+\s+){1,2}(?:дн|месяц)|по\s+(?:окончани|истечени)|переход\w*\s+(?:\w+\s+){0,2}на\s+(?:тариф|t-|т-|абонем)"
    r"|перейд\w+\s+(?:\w+\s+){0,2}на|продлен|продлит|продлева|оста[её]тесь\s+на|в\s+дальнейшем"
    # живые формулировки (v13): «когда акция закончится, продлевается абонемент…»,
    # «дальше по умолчанию абонемент…», «по умолчанию продление…»
    r"|(?:когда|как)\s+(?:\w+\s+){0,2}(?:акци\w*\s+)?(?:законч|истеч|кончит)|закончится\s+акци|окончани\w*\s+акци"
    r"|дальше\s*,?\s*(?:по\s+умолчанию|абонемент|тариф|[tт]\s*-?\s*\d|\d)|по\s+умолчанию\s+(?:\w+\s+){0,2}(?:абонем|продл|тариф)"
    # «потом T-400, 1700 в месяц», «потом 1700 в месяц», «потом тысяча семьсот» (dev s05, s06, s11);
    # не «потом увеличить скорость до 800»: сразу после «потом» — тариф или сумма
    r"|потом\s*,?\s*(?:[tт]\s*-?\s*\d|\d[\d\s]{2,}\s*(?:руб|₽|в\s+месяц|/\s*мес)|тысяч|(?:две|три)\s+тысяч"
    r"|(?:семь|восемь|девять|шесть|пять)сот)", re.I)
_MONEY_WORDS = re.compile(r"\d{3,}|\d\s*\.\s*\d{3}|рубл|тысяч|(?:семь|восемь|девять|шесть|пять)сот", re.I)
_FUTURE = ("после", "потом", "дальше", "переход", "перейд", "абонемент", "продлен", "продлит", "тарифный план", "в дальнейшем")


def apply_fact_rules(results: dict, facts: dict, pairs: list[dict], turns: list[dict], diag: dict | None = None) -> None:
    """Пункты, которые надёжнее решать по фактам, чем суждением модели: цена после акции, адрес, резюме."""
    by = []
    if "price_after_promo" in results:
        r = price_after_promo_rule(facts, pairs, turns)
        if r is not None:
            results["price_after_promo"] = r
            by.append("price_after_promo")
    if "address" in results and "ADDRESS" in facts:
        ad = facts["ADDRESS"] or next((k for k, t in enumerate(turns, 1) if t["role"] == "operator"
                                       and _ADDR.search(t["text"])), None)  # модель иногда не находит — страхуем словами
        results["address"] = ({"value": True, "refs": [ad], "why": ""} if ad else
                              {"value": False, "refs": [], "why": "адрес не прозвучал от специалиста"})
        by.append("address")
    if "summary" in results and "SUMMARY" in facts:
        sm = facts["SUMMARY"]
        if sm and turns and not is_summary(turns[sm - 1]["text"]):
            sm = None  # модель указала прощание («спасибо, хорошего дня») как резюме — GigaChat, «Трактовка адреса», 28.11
        results["summary"] = ({"value": True, "refs": [sm], "why": ""} if sm else
                              {"value": False, "refs": [], "why": "нет итогового резюме условий"})
        if sm and turns:
            gaps = summary_gaps(turns, sm)
            if gaps:  # резюме есть, но неполное — некритично (ответ ментора: «хороший, но не идеальный»)
                results["summary"] = {"value": False, "refs": [sm], "severity": "minor",
                                      "why": "резюме неполное: не прозвучали " + ", ".join(gaps)}
        by.append("summary")
    if diag is not None:
        diag["decided_by_facts"] = by


# ---------- 2. вопрос → ответ ----------

PAIRS_SYSTEM = """Ты анализируешь звонок клиента в отдел продаж интернет-провайдера SkyNet. Реплики пронумерованы.
После диалога дан список ВСЕХ реплик клиента. Для КАЖДОЙ из них реши: содержит ли она содержательный вопрос или сомнение
(о цене, акции, сроках, оборудовании, условиях, подключении; «дорого», «подумаю», «а потом сколько» — тоже, даже без знака «?»).
Не считаются вопросом: приветствие, «да», «хорошо», согласие, рассказ о себе, переспрос «что?», а также вводная
просьба в начале звонка («хочу подключить интернет, сориентируете?», «звоню узнать про интернет») — это цель звонка.
Ответ ПО СУЩЕСТВУ на вопрос о цене — только реплика, где названа сумма. Уклончивое «потом перейдёте на тарифный план»,
«выберете под себя», «там вариантов много» без суммы — НЕ ответ: ставь «-» или более позднюю реплику с суммой.

Для каждой реплики клиента из списка выведи РОВНО одну строку:
<номер реплики> | <номер ПЕРВОЙ реплики специалиста, где он ответил ПО СУЩЕСТВУ, или -> | <money|terms|other> | <суть до 6 слов>
либо, если вопроса нет:
<номер реплики> | нет
money — цена, стоимость, оплата, цена после акции; terms — условия акции, сроки, подключение, оборудование, договор; other — остальное.
Если специалист сначала говорит о другом (например, оформляет заявку) и отвечает позже — укажи ту позднюю реплику.
Если клиент сам выбрал вариант и попутно усомнился («наверное, полгода, на год дороговато»), а специалист принял этот
выбор и оформил его — это ответ, укажи эту реплику специалиста.

Пример (значения условные):
2 | нет
4 | 5 | terms | есть ли подключение в доме
8 | 13 | money | цена после акции
11 | - | other | можно ли свой роутер"""

_PAIR = re.compile(r"^\s*\[?(\d+)\]?\s*\|\s*\[?(\d+|-|нет)\]?\s*\|\s*(money|terms|other)\s*\|\s*(.*)$", re.I)


_SUMMARY_PARTS = {
    "тариф": re.compile(r"хочу\s+скайн|\b[tт]-?\s?\d{3}|мегабит|мбит|абонемент|тариф", re.I),
    "сумма": re.compile(r"\d[\d\s.]{2,}\s*(?:руб|₽)|\b\d{3,5}\b(?!\s*(?:мегабит|мбит))", re.I),
    "адрес": re.compile(r"адрес|улиц|проспект|\bдом\b|квартир|\bкв\.?\s*\d|корпус|\b[А-Я][а-я]+(?:ая|ого|ова|ева|ина|ская)\s*,?\s+\d", re.I),
    "визит": re.compile(r"мастер|визит|перезвон|позвон|инженер|\d{1,2}\s+(?:январ|феврал|март|апрел|ма[яй]|июн|июл|август|сентябр|октябр|ноябр|декабр)|завтра|понедельник|вторник|сред[ау]|четверг|пятниц|суббот|воскресен|\b\d{1,2}\s?[:.]\s?\d{2}\b|\bв\s+\d{1,2}\b|с\s+\d{1,2}\s+до", re.I),  # «16 .00» — так пишет ASR
}


_EQUIP_TALK = re.compile(r"роутер|раутер|оборудован|приставк|терминал|mesh|меш", re.I)


_NAME_ASK = re.compile(r"как\s+(?:к\s+вам\s+)?(?:можно\s+)?(?:обращаться|вас\s+зовут)|ваш[уе]\s+(?:фамили|имя|фио)|фамилию|\bфио\b", re.I)


def client_names(turns: list[dict]) -> set[str]:
    """Имя/фамилия клиента из разговора: ответ клиента на «как к вам обращаться / фамилию» и «Мария, верно?» специалиста.
    Возвращает основы слов (первые 4 буквы) — для сверки с падежами («Мария» / «Марию»)."""
    names: set[str] = set()
    for k, t in enumerate(turns[:-1]):
        if t["role"] == "operator" and _NAME_ASK.search(t["text"]) and turns[k + 1]["role"] == "client":
            names |= {w[:4].lower().replace("ё", "е") for w in re.findall(r"\b[А-ЯЁ][а-яё]{2,}", turns[k + 1]["text"])}
        m = re.search(r"\b([А-ЯЁ][а-яё]{3,})(?:\s+[А-ЯЁ][а-яё]+)?,?\s+верно\?", t["text"]) if t["role"] == "operator" else None
        if m:
            names.add(m.group(1)[:4].lower().replace("ё", "е"))
    return names - {"здра", "добр", "алло", "спас", "сейч", "да"}


def summary_gaps(turns: list[dict], sm: int) -> list[str]:
    """Чего не хватает в резюме по скрипту ментора (шаг 9: «ФИО, что выбрали, оборудование, адрес и т.д.»; «резюме нужно
    всегда»). Обязательно: имя клиента (если известно), что выбрано (тариф или цена), адрес; при подключении — дата
    визита, и оборудование, если о нём говорили. Смотрим реплику-резюме и следующие две реплики специалиста."""
    prev = next((k for k in range(sm - 1, max(0, sm - 3), -1) if turns[k - 1]["role"] == "operator"), None)
    confirm = prev and re.search(r"(?:верно|правильно|так)\s*\?\s*$", turns[prev - 1]["text"].strip(), re.I)
    start = prev if confirm else sm  # резюме бывает разбито: «Олег, мы по Дыбенко 25, верно?» — «Итак: …» (m10)
    text = _strip_ids(" ".join([t["text"] for t in turns[start - 1:] if t["role"] == "operator"][:4])).replace("ё", "е")
    renewal = renewal_call(turns)
    gaps = []
    names = client_names(turns[:sm - 1])
    if names and not any(n in text.lower() for n in names):
        gaps.append("имя клиента")
    if not (_SUMMARY_PARTS["тариф"].search(text) or _SUMMARY_PARTS["сумма"].search(text)):
        gaps.append("выбранный тариф и цена")
    if not (_SUMMARY_PARTS["адрес"].search(text) or _ADDR.search(text)):
        gaps.append("адрес")
    if not renewal and not _SUMMARY_PARTS["визит"].search(text):
        gaps.append("дата визита")
    talked_equipment = any(t["role"] == "operator" and _EQUIP_TALK.search(t["text"]) for t in turns[:sm - 1])
    if not renewal and talked_equipment and not _EQUIP_TALK.search(text):
        gaps.append("оборудование")
    return gaps


def _strip_ids(text: str) -> str:
    """Номер заявки — не сумма («заявка 60745», «заявка номер 62 080»)."""
    return re.sub(r"заявк\w*\s*(?:номер\s*|№\s*)?[\d\s]{3,}", "заявка ", text, flags=re.I)


def is_summary(text: str) -> bool:
    """Реплика-резюме: прозвучали хотя бы два элемента условий (тариф/скорость, сумма, адрес, визит). Модель называет
    номер реплики, код проверяет её текст — прощание «спасибо, хорошего дня» резюме не считается."""
    text = _strip_ids(text)
    return sum(bool(rx.search(text)) for rx in _SUMMARY_PARTS.values()) >= 2


_FACT = re.compile(r"^\s*(PROMO|AFTER_PROMO|AGREE|ADDRESS|SUMMARY)\s*[:=]?\s*(\d+|-)", re.I)


def parse_facts(raw: str, turns: list[dict]) -> dict:
    facts = {}
    for line in raw.splitlines():
        m = _FACT.match(line.strip())
        if m:
            k, v = m.group(1).upper(), m.group(2)
            facts[k] = int(v) if v.isdigit() else None
    if facts.get("AFTER_PROMO") and not (1 <= facts["AFTER_PROMO"] <= len(turns)
                                         and turns[facts["AFTER_PROMO"] - 1]["role"] == "operator"):
        facts["AFTER_PROMO"] = None
    if facts.get("AGREE") and not (1 <= facts["AGREE"] <= len(turns) and turns[facts["AGREE"] - 1]["role"] == "client"):
        facts["AGREE"] = None
    for k in ("ADDRESS", "SUMMARY"):  # должны быть репликами специалиста
        if facts.get(k) and not (1 <= facts[k] <= len(turns) and turns[facts[k] - 1]["role"] == "operator"):
            facts[k] = None
    return facts


_AFTER_WORDS = ("после", "потом", "дальше", "закончит", "кончит", "через четыре", "через 4", "в следующ")


_RENEWAL = re.compile(r"акци\w*\s+(?:\w+\s+){0,4}(?:заканчива|законч|истека)|(?:заканчива|истека)\w*\s+(?:\w+\s+){0,2}акци"
                      r"|выставлено\s+продление", re.I)


def renewal_call(turns: list[dict] | None) -> bool:
    """Звонок о продлении после акции: в первых репликах специалиста — «акция заканчивается», «по умолчанию продление»."""
    ops = [t for t in (turns or []) if t["role"] == "operator"][:2]
    return any(_RENEWAL.search(t["text"]) for t in ops)


def price_after_promo_rule(facts: dict, pairs: list[dict], turns: list[dict] | None = None) -> dict | None:
    """Решение по «цене после акции» из извлечённых фактов (код, а не модель). None — фактов нет, оставляем модель."""
    if "PROMO" not in facts:
        return None
    if not facts["PROMO"]:
        return {"value": "na", "refs": [], "why": ""}
    if turns and any(t["role"] == "operator" and _PROMO_NOT_ELIGIBLE.search(t["text"]) for t in turns):
        return {"value": "na", "refs": [], "why": ""}  # акция клиенту не положена — цена «после акции» не про него
    ap, agree = facts.get("AFTER_PROMO"), facts.get("AGREE")
    # (v9 «клиент не согласился -> не применимо» откатано в v10: противоречит определению пункта в чек-листах)
    def future_price(k: int) -> bool:
        t = turns[k - 1]
        # явная фраза о времени после акции + сумма. Не годятся: «потом увеличить скорость до 800»,
        # «оплата после проведения работ», «4 месяца используете, потом переходите на тарифный план» (нет суммы)
        return (t["role"] == "operator" and bool(_AFTER_PROMO_PHRASE.search(t["text"]))
                and bool(_MONEY_WORDS.search(t["text"])))
    if ap and turns and not future_price(ap):
        ap = None  # «месяц выходит по 575 ₽» — это акционная цена, а не цена после акции
    if turns:  # модель часто указывает на итоговое резюме, а не на первое упоминание — берём самое раннее
        early = next((k for k in range(1, (ap or len(turns) + 1)) if future_price(k)), None)
        ap = early or ap
    def about_after(p):  # вопрос клиента именно о будущей цене, а не о цене вообще
        q_text = (turns[p["q"] - 1]["text"] if turns else p.get("gist", "")).lower()
        return any(w in q_text for w in _AFTER_WORDS)
    asked = next((p for p in pairs if p.get("a") == ap and about_after(p)), None) if ap else None
    if asked and renewal_call(turns):
        # звонок о продлении: его тема — что будет после акции, вопрос клиента «а что дальше?» опережает специалиста
        # естественно; главное — назвал ли он конкретную цену до согласия (m06, v13)
        asked = None
    if ap is None:
        return {"value": False, "refs": [agree] if agree else [], "why": "цена после акции не названа"}
    if agree and ap > agree:
        return {"value": False, "refs": [agree, ap], "why": "цена после акции названа после согласия клиента"}
    if asked:
        return {"value": False, "refs": [asked["q"], ap], "why": "назвал цену после акции только после вопроса клиента"}
    return {"value": True, "refs": [ap], "why": ""}


def detect_pairs(turns: list[dict], llm: LLM, meta: dict | None = None, diag: dict | None = None) -> list[dict]:
    client = [k for k, t in enumerate(turns, 1) if t["role"] == "client"]
    user = f"{format_numbered(turns)}\n\nРеплики клиента для разбора: {', '.join(map(str, client))}"
    raw = llm.chat([{"role": "system", "content": PAIRS_SYSTEM}, {"role": "user", "content": user}],
                   max_tokens=40 + 22 * len(client), meta=meta)
    pairs, seen = [], set()
    for line in raw.splitlines():
        m = _PAIR.match(line.strip())
        if not m:
            continue
        q = int(m.group(1))
        a = int(m.group(2)) if m.group(2).isdigit() else None
        ok_q = 1 <= q <= len(turns) and turns[q - 1]["role"] == "client"
        if not ok_q or q in seen:
            if diag is not None:
                diag["invalid_pairs"] = diag.get("invalid_pairs", 0) + 1
            continue
        topic = m.group(3).lower()
        asks_amount = bool(_ASKS_AMOUNT.search(turns[q - 1]["text"])) and ("?" in turns[q - 1]["text"] or topic == "money")
        if asks_amount:
            topic = "money"  # по тексту клиента, а не по теме от модели (GigaChat метил «что после акции?» как terms)
        if a is not None and not (q < a <= len(turns) and turns[a - 1]["role"] == "operator"):
            # «ответ» раньше вопроса: по деньгам это обычно акционная цена вместо ответа -> ответа нет;
            # по прочим темам — специалист уже сказал это раньше -> вопрос закрыт, не замечание
            if diag is not None:
                diag["pair_answer_fixed"] = diag.get("pair_answer_fixed", 0) + 1
            if topic != "money":
                seen.add(q)
                continue
            a = None
        seen.add(q)
        if is_intro_request(turns, q) and topic != "money":
            continue  # «хочу подключить, сориентируете?» в начале — цель звонка, а не вопрос (запись ментора, v13)
        if asks_amount:
            # клиент спросил о сумме: ответ ищет код — первая реплика специалиста после вопроса с суммой (для «после
            # акции» — и с фразой о будущем); номер от модели не важен (она путала, а то и указывала реплику до вопроса)
            nxt = next((j for j in range(q + 1, len(turns) + 1) if turns[j - 1]["role"] == "operator"), None)
            a = verified_money_answer(turns, q, nxt) if nxt else None
        pairs.append({"q": q, "a": a, "topic": topic, "gist": m.group(4).strip()})
    # вопрос о деньгах, который модель пропустила (GigaChat нестабильно: «А что после акции будет?» на 1:46 в записи
    # ментора то включал, то нет) — код добавляет и сам ищет реплику с суммой
    listed = {p["q"] for p in pairs} | seen
    for k, t in enumerate(turns, 1):
        if t["role"] == "client" and k not in listed and "?" in t["text"] and _ASKS_AMOUNT.search(t["text"]):
            nxt = next((j for j in range(k + 1, len(turns) + 1) if turns[j - 1]["role"] == "operator"), None)
            a = verified_money_answer(turns, k, nxt) if nxt else None
            pairs.append({"q": k, "a": a, "topic": "money", "gist": "вопрос о цене (код)"})
            seen.add(k)
    # сомнение клиента, на которое специалист сразу согласился с уходом («подумаем» -> «ну ладно, думайте»): модель часто
    # не считает это вопросом (dev s12) — код добавляет как сомнение без ответа
    for k, t in enumerate(turns, 1):
        nxt = next((j for j in range(k + 1, len(turns) + 1) if turns[j - 1]["role"] == "operator"), None)
        if (t["role"] == "client" and k not in seen and _DOUBT.search(t["text"]) and nxt
                and _ACCEPTS_LEAVING.search(turns[nxt - 1]["text"])):
            pairs.append({"q": k, "a": None, "topic": "money" if re.search(r"дорог|цен|денег|деньг", t["text"], re.I) else "other",
                          "gist": "сомнение клиента без ответа (код)"})
    return pairs


_ASKS_AMOUNT = re.compile(r"сколько|\bпоч[её]м\b|цен[аыу]|стои|стоимост|дорог|после\s+акци|а\s+потом|а\s+дальше", re.I)
_DOUBT = re.compile(r"подума|посовету|не\s+уверен|дорого|дороговат|не\s+знаю", re.I)
_ACCEPTS_LEAVING = re.compile(r"думайте|как\s+хотите|звоните,?\s+если|если\s+что,?\s+звоните|ну\s+ладно|до\s+свидания|всего\s+доброго", re.I)


_INTRO = re.compile(r"подключ|провести|узнать|хочу|хотел|интересует|сориентир", re.I)


def is_intro_request(turns: list[dict], q: int) -> bool:
    """Одна из двух первых реплик клиента с просьбой о подключении — цель звонка."""
    first = [k for k, t in enumerate(turns, 1) if t["role"] == "client"][:2]
    return q in first and bool(_INTRO.search(turns[q - 1]["text"]))


def verified_money_answer(turns: list[dict], q: int, a: int) -> int | None:
    """Код проверяет «ответ» модели на вопрос о деньгах: в реплике должна быть сумма (для вопроса «что после акции» —
    ещё и фраза о времени после акции). Иначе — первая такая реплика специалиста дальше по разговору или «нет ответа».
    GigaChat засчитывал уклончивое «потом перейдёте на тарифный план» как ответ (запись ментора, 1:46; m02)."""
    about_after = any(w in turns[q - 1]["text"].lower() for w in _AFTER_WORDS)
    def ok(k: int) -> bool:
        t = turns[k - 1]
        if t["role"] != "operator" or not _MONEY_WORDS.search(t["text"]):
            return False
        return not about_after or bool(_AFTER_PROMO_PHRASE.search(t["text"]))
    return next((k for k in range(a, len(turns) + 1) if ok(k)), None)


_QUESTION_CUE = re.compile(
    r"\?|сколько|почем|почему|зачем|\bкак\b|как(?:ой|ая|ое|ие)\b|когда|\bгде\b|можно|\bли\b|а что|а если|а после|а потом"
    r"|дорог|подума|посовет|не уверен|не знаю|сомнева|интересно|нужен|нужна|нужно|обязательно|точно\b|правда\b", re.I)


def pair_severity(p: dict, turns: list[dict]) -> tuple[str | None, dict]:
    """Матрица критичности (детерминированно). -> (severity или None, если ответ вовремя; детали)."""
    q, a, topic = p["q"], p["a"], p["topic"]
    if not _QUESTION_CUE.search(turns[q - 1]["text"]):
        # модель приняла согласие («Хорошо, давайте абонемент») за вопрос — без признака вопроса/сомнения не считаем
        return None, {"kind": "no_question_cue"}
    if a is None:
        return ("critical" if topic in ("money", "terms") else "minor"), {"kind": "unanswered"}
    lag_turns = a - q
    tq, ta = turns[q - 1], turns[a - 1]
    lag_sec = round(ta["start"] - tq["end"], 1) if "start" in ta and "end" in tq else None
    late = lag_turns >= LATE_TURNS or (lag_sec is not None and lag_sec >= LATE_SEC)
    det = {"kind": "late" if late else "ok", "lag_turns": lag_turns, "lag_sec": lag_sec}
    if not late:
        return None, det
    closed = any(turns[k - 1]["role"] == "operator" and any(w in turns[k - 1]["text"].lower() for w in CLOSE_WORDS)
                 for k in range(q + 1, a))
    det["closed_before_answer"] = closed
    return ("critical" if topic == "money" and closed else "minor"), det


# ---------- сборка замечаний ----------

def short(text: str, limit: int = 110) -> str:
    """Модель часто пишет пояснение длиннее «8 слов» — режем по границе слова."""
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0].rstrip(",.;:—-") + "…"


def _span(turns: list[dict], refs: list[int]) -> tuple[float | None, float | None]:
    """Метка на волне — первая упомянутая реплика и идущие сразу за ней; остальные ссылки остаются цитатами.
    (Было min..max по всем ссылкам: замечание по репликам 4, 8, 10, 12 закрашивало почти весь звонок — 28.11.)"""
    ks = sorted(k for k in refs if 1 <= k <= len(turns) and "start" in turns[k - 1])
    if not ks:
        return None, None
    run = [ks[0]]
    for k in ks[1:]:
        if k - run[-1] <= 2:  # соседние реплики (через одну — реплику собеседника)
            run.append(k)
        else:
            break
    return turns[run[0] - 1]["start"], turns[run[-1] - 1]["end"]


def explain(why: str, item: dict, quoted: list[str]) -> str:
    """Пояснение замечания. Пустое или просто кусок цитируемой реплики (модель скопировала цитату вместо объяснения —
    запись «Трактовка адреса», 28.11) -> понятная формулировка пункта из чек-листа."""
    w = " ".join(str(why).split()).strip(" .…«»\"")
    norm = lambda x: re.sub(r"[^\w]+", " ", x.lower()).strip()  # noqa: E731
    if not w or (len(norm(w)) >= 12 and any(norm(w) in norm(q) for q in quoted)):
        return short(fail_hint(item))
    return short(why)


def fail_hint(item: dict) -> str:
    """Пояснение по умолчанию, если модель не объяснила замечание: поле fail_hint пункта чек-листа."""
    return item.get("fail_hint") or f"Не выполнено: {item.get('title', '').lower()}"


def build_findings(results: dict, pairs: list[dict], checklist: dict, turns: list[dict],
                   tariff_ref: dict | None) -> tuple[list[dict], list[str], list[dict]]:
    """-> (findings, na-пункты, flags)."""
    findings, na, flags = [], [], []
    for i in checklist["items"]:
        r = results.get(i["id"])
        if not r or i.get("kind") == "pair":
            continue
        if r["value"] == "na":
            na.append(i["id"])
        elif i.get("kind") == "flag":
            if r["value"] is True:
                flags.append({"id": i["id"], "title": i["title"], "turns": r["refs"], "why": r["why"]})
        elif r["value"] is False:
            t0, t1 = _span(turns, r["refs"])
            findings.append({
                "criterion": i["id"], "title": i["title"], "severity": r.get("severity") or i.get("severity", "minor"),
                "turns": r["refs"], "t_start": t0, "t_end": t1, "linked_t": None, "lag_turns": None, "lag_sec": None,
                "why": explain(r["why"], i, [turns[k - 1]["text"] for k in r["refs"]]),
                "evidence": " / ".join(turns[k - 1]["text"] for k in r["refs"]),
                "tariff_ref": r.get("tariff_ref") or (tariff_ref if i.get("uses_tariffs") else None),
                **({"verified_by_code": r["verified"]} if "verified" in r else {}),
            })
    pair_item = next((i for i in checklist["items"] if i.get("kind") == "pair"), None)
    if pair_item:
        for p in pairs:
            sev, det = pair_severity(p, turns)
            if sev is None:
                continue
            tq = turns[p["q"] - 1]
            if det["kind"] == "unanswered":
                why = f"вопрос «{p['gist']}» остался без ответа"
            else:
                lag = f"{det['lag_turns']} реплик" + (f", {det['lag_sec']:.0f} с" if det.get("lag_sec") is not None else "")
                why = f"ответ на «{p['gist']}» через {lag}" + (", после попытки оформить заявку" if det.get("closed_before_answer") else "")
            refs = [p["q"]] + ([p["a"]] if p["a"] else [])
            findings.append({
                "criterion": pair_item["id"], "title": pair_item["title"], "severity": sev, "turns": refs,
                "t_start": tq.get("start"), "t_end": tq.get("end"),
                "linked_t": turns[p["a"] - 1].get("start") if p["a"] else None,
                "lag_turns": det.get("lag_turns"), "lag_sec": det.get("lag_sec"), "why": why,
                "evidence": " / ".join(turns[k - 1]["text"] for k in refs), "topic": p["topic"],
                "tariff_ref": tariff_ref if p["topic"] == "money" else None,
            })
    findings.sort(key=lambda f: (f["t_start"] if f["t_start"] is not None else 1e9, f["turns"][0] if f["turns"] else 1e9))
    for k, f in enumerate(findings, 1):
        f.update(id=f"f{k}", source="agent", status="pending", comment="", decided_at=None)
    return findings, na, flags


# ---------- 3. коучинг ----------

def coach(turns: list[dict], findings: list[dict], llm: LLM, meta: dict | None = None) -> tuple[list[str], dict]:
    issues = "\n".join(f"- {f['id']} [{f['severity']}] {f['title']} (реплики {', '.join(map(str, f['turns'])) or '-'}): {f['why']}"
                       for f in findings) or "- замечаний нет"
    data = llm.chat_json(
        f"""Звонок:
{format_numbered(turns)}

Замечания:
{issues}

Верни ТОЛЬКО JSON:
{{"summary": ["3–5 коротких строк: что хотел клиент, что предложено, цена, чем закончилось"],
"good_points": ["[номер реплики] до 2 удачных моментов специалиста, одной строкой каждый"],
"action_items": [{{"finding_id": "f1", "better_phrase": "одна фраза, как сказать лучше в этот момент"}}]}}

Правила для summary: только факты из реплик. Цифры, цены и оценки клиента («10 из 10») передавай дословно,
не толкуй их и не добавляй выводов, которых нет в разговоре. Распознавание речи могло исказить отдельные слова —
непонятные слова не пересказывай.""",
        system="Ты наставник специалистов отдела продаж SkyNet. Пиши кратко, по делу, на русском. Отвечаешь строго в формате JSON.",
        max_tokens=900, meta=meta)
    summary = checked_summary([str(s) for s in (data.get("summary") or [])][:5], turns)
    ids = {f["id"] for f in findings}
    actions = [a for a in data.get("action_items") or [] if isinstance(a, dict) and a.get("finding_id") in ids]
    return summary, {"good_points": [good_point_text(g) for g in (data.get("good_points") or [])][:2], "action_items": actions}


def checked_summary(lines: list[str], turns: list[dict]) -> list[str]:
    """Строка выжимки с числом, которого нет в разговоре, не показывается: модель додумывает цифры из неразборчивых слов
    («Несчатка» -> «оценка 5», запись «Трактовка адреса», 28.11). Числа сверяются с текстом реплик (2 300 = 2300)."""
    said = set(re.findall(r"\d+", re.sub(r"(?<=\d)[\s.,](?=\d{3}\b)", "", " ".join(t["text"] for t in turns))))
    out = []
    for line in lines:
        line_n = re.sub(r"\b(\d{1,2})[:.]00\b", r"\1", line)  # «14:00» = «14» (время в выжимке пишут с минутами)
        nums = re.findall(r"\d+", re.sub(r"(?<=\d)[\s.,](?=\d{3}\b)", "", line_n))
        if all(n in said for n in nums):
            out.append(line)
    return out


def good_point_text(g) -> str:
    """Удачный момент — строкой «[N] описание». Модель иногда отдаёт объект {replica_num, description}
    или его текстовое представление (пойман 28.11 в карточке оператора)."""
    import ast
    if isinstance(g, str) and g.strip().startswith("{"):
        try:
            g = ast.literal_eval(g.strip())
        except (ValueError, SyntaxError):
            return g
    if isinstance(g, dict):
        k = g.get("replica_num") or g.get("turn") or g.get("replica")
        text = g.get("description") or g.get("text") or " ".join(str(v) for v in g.values() if isinstance(v, str))
        return f"[{k}] {text}" if k else str(text)
    return str(g)


def tariff_basis(diag: dict) -> dict:
    """Основание замечаний о ценах: тариф, по которому специалист назвал цену (а не первый упомянутый); иначе — общий справочник.
    Одна функция для разбора и для пересчёта правил (scripts/reapply_rules.py), чтобы основание не расходилось."""
    trefs = diag.get("tariff_refs") or []
    main = _offered_tariff(diag.get("prices") or [], trefs)
    if not main:
        return tariffs_digest()[1]
    return {"url": main["url"], "fetched_at": main["fetched_at"], "name": main["name"],
            "assumption": any(r["assumption"] for r in trefs)}


def _offered_tariff(prices: list[dict], trefs: list[dict]) -> dict | None:
    """Основание замечания — тариф из первого ценового факта специалиста («Хочу СкайНэт 400 | 2300 | акция»); раньше
    брался первый упомянутый в разговоре («есть 100 и 400» -> 100), запись ментора «Стоимость после акции»."""
    if not trefs:
        return None
    from app.price_check import book, match_rows
    names = {r["name"]: r for r in trefs}
    for f in sorted(prices, key=lambda x: x["turn"]):
        if f.get("sum") is None:
            continue
        for row in match_rows(f["item"]):
            if row["kind"] == "tariff" and row["name"] in names:
                return names[row["name"]]
        # «400 Мбит/с (акционный абонемент)» без названия — по скорости (и акции, если период «акция»)
        m = re.search(r"(\d{3,4})\s*(?:мбит|мегабит)", f["item"], re.I)
        speed = f.get("speed") or (int(m.group(1)) if m else None)
        if speed:
            rows = [r for r in book() if r["kind"] == "tariff" and r.get("speed") == speed and r["name"] in names]
            rows.sort(key=lambda r: ("акция" not in r["per"]) == (f["period"] == "акция"))
            if rows:
                return names[rows[0]["name"]]
        # без названия и скорости («– | 2300 | акция») — по сумме: единственный тариф, у которого она допустима для периода
        per = {"акция": "акция", "мес": "мес", "3мес": "3мес", "6мес": "6мес", "год": "год"}.get(f["period"].replace(" ", ""))
        if per:
            hits = [r for r in book() if r["kind"] == "tariff" and r["name"] in names and any(abs(f["sum"] - v) <= 10 for v in r["per"].get(per, ()))]
            if len(hits) == 1:
                return names[hits[0]["name"]]
    return trefs[0]


# ---------- точка входа ----------

def review(turns: list[dict], checklist: dict | None = None, llm: LLM | None = None, use_calibration: bool = False,
           with_coaching: bool = True, with_pairs: bool = True) -> dict:
    """Полный разбор реплик -> поля звонка: findings, na, flags, summary, coaching, values, pairs, diag.
    use_calibration=False по умолчанию: подмешивание снятых замечаний в промпт на модели 9B не дало эффекта
    (эксперимент: F1 0,78 без vs 0,74 с), решения руководителя идут в паспорт доверия и журнал."""
    from app.storage import get_calibration_stats

    checklist = checklist or load_checklist()
    llm = llm or LLM()
    meta, t0 = {}, time.time()
    precedents = None
    if use_calibration:
        stats = get_calibration_stats()
        precedents = {c: s["precedents"] for c, s in stats.items() if s["precedents"]} or None
    results, diag = assess(turns, checklist, llm, precedents, meta)
    pairs = detect_pairs(turns, llm, meta, diag) if with_pairs else []
    facts = extract_facts(turns, llm, meta)
    diag["facts"] = facts
    apply_fact_rules(results, facts, pairs, turns, diag)
    if "accurate_info" in results:
        from app.price_check import decide_accurate_info, extract_prices

        prices = extract_prices(turns, llm, meta)
        diag["prices"] = prices
        results["accurate_info"] = decide_accurate_info(results["accurate_info"], prices, turns)
    findings, na, flags = build_findings(results, pairs, checklist, turns, tariff_basis(diag))
    summary, coaching = [], {}
    if with_coaching:
        try:
            summary, coaching = coach(turns, findings, llm, meta)
        except Exception as e:  # noqa: BLE001 — сбой коучинга (битый JSON) не должен ронять разбор звонка
            diag["coach_error"] = str(e)[:200]
    diag.update(seconds=round(time.time() - t0, 1), calls=meta.get("calls", 0),
                completion_tokens=meta.get("completion_tokens", 0), calibration_used=bool(precedents))
    values = {k: v["value"] for k, v in results.items()}
    # результат по КАЖДОМУ пункту: руководитель видит не только замечания, но и где пункт выполнен (проверяемость «✓»)
    checks = {k: {"value": v["value"], "refs": [r for r in (v.get("refs") or []) if isinstance(r, int)]}
              for k, v in results.items()}
    return {"findings": findings, "na": na, "flags": flags, "summary": summary, "coaching": coaching,
            "values": values, "checks": checks, "pairs": pairs, "diag": diag, "llm": llm.label}
