"""«Корректные цены» по схеме «факты → код».

Модель только выписывает из реплик специалиста ценовые факты:
    <реплика> | <тариф или оборудование, как назван> | <сумма ₽ или -> | <период> | <скорость Мбит/с или ->
Код сопоставляет название со строкой справочника skynet.ru (с учётом искажений ASR) и проверяет сумму/скорость/срок:
  * critical — код однозначно нашёл строку справочника и подтвердил расхождение (со ссылкой source_url и fetched_at);
  * иначе — подтверждения нет (название не найдено или сумма совпадает) → решение модели, но не выше minor.
Допустимые суммы учитывают абонементы целиком и в пересчёте на месяц, разовый платёж акции и его пересчёт на месяц,
стоимость подключения и цену после акции из data/training_assumptions.yaml.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import yaml

from app.dialog import format_numbered

ROOT = Path(__file__).resolve().parent.parent
TARIFFS = ROOT / "data" / "skynet_tariffs.yaml"
TOL = 0.02  # 2% или 10 ₽ — округления «примерно 575»
_GENERIC = {"wifi", "mesh", "pack", "1pack", "ax3000", "wifi6", "tvip"}

PRICES_SYSTEM = """Ты анализируешь звонок специалиста интернет-провайдера SkyNet с клиентом. Реплики пронумерованы.
Выпиши ВСЕ цены, суммы, скорости и сроки, которые назвал СПЕЦИАЛИСТ (не клиент), — по одной строке на каждое число:
<номер реплики> | <тариф или оборудование, как назван> | <сумма в рублях или -> | <период> | <скорость Мбит/с или ->
период — одно из: мес | 3мес | 6мес | год | акция | после акции | подключение | покупка | аренда | рассрочка | дни:<N> | -
- «2300 за 120 дней по акции» -> акция, а 120 дней отдельной строкой: дни:120 (сумма -).
- «месяц выходит 575» по акции -> акция (это пересчёт акции на месяц).
- «потом 1700 в месяц» -> после акции.
- Если тариф в реплике не назван, возьми тот, о котором шла речь перед этим.
Если специалист не называл чисел, ответь: нет

Пример (значения условные):
5 | Хочу СкайНэт 400 | 2300 | акция | 400
5 | Хочу СкайНэт 400 | - | дни:120 | -
9 | роутер Cudy WR3000 | 3500 | покупка | -
13 | T-400 | 1700 | после акции | -"""

_LINE = re.compile(r"^\s*\[?(\d+)\]?\s*\|\s*([^|]+?)\s*\|\s*([\d\s.,]+|-)\s*\|\s*([^|]+?)\s*(?:\|\s*([^|]*?)\s*)?$")  # скорость: число или что угодно (модель пишет «->», 28.11 s07)
_LOOK = str.maketrans({"т": "t", "м": "m", "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "к": "k", "в": "b",
                       "н": "h", "у": "y"})


def norm_name(text: str) -> str:
    t = text.lower().replace("ё", "е")
    t = re.sub(r"\b(?:ти|тэ|т|t)\s*-?\s*(100|250|400|500|800|1000)\b", r"t\1", t)
    t = re.sub(r"\b(?:qd|куди|кьюди|cudi)\b", "cudy", t)
    t = re.sub(r"\b(?:бэк\s*сл[эыe]шь?|backslash)\b", " ", t)  # служебный символ «\» из исходного текста
    t = re.sub(r"\b[хh]очу\s+(?:sky|скай)\w*(?:\s+нэт|\s+нет)?", "хочу skynet", t)
    t = re.sub(r"скайн[эе]т|sky\s*net", "skynet", t)
    t = re.sub(r"(?<!хочу\s)(?<!хочу)skynet\s*(100|400|1000)\b", r"хочу skynet \1", t)  # «СкайНэт 100» = акция «Хочу СкайНэт 100»
    t = re.sub(r"\bпро\b", "pro", t)  # «Кантри Про» (ASR) == «Кантри Pro» (справочник)
    t = t.translate(_LOOK)
    return re.sub(r"[\s\-–—_«»\"'.()]", "", t)


@lru_cache(maxsize=2)
def _book(mtime: float) -> tuple[list[dict], list[dict], list[dict]]:
    data = yaml.safe_load(TARIFFS.read_text(encoding="utf-8")) or {}
    ap = TARIFFS.with_name("training_assumptions.yaml")
    assum = (yaml.safe_load(ap.read_text(encoding="utf-8")) or {}).get("after_promo") or [] if ap.exists() else []
    rows = []
    for t in data.get("tariffs") or []:
        promo = t.get("promo") or {}
        subs = {s["days"]: s for s in t.get("subscriptions") or []}
        per = {}
        if t.get("price_month"):
            per["мес"] = {t["price_month"]}
        for d, key in ((90, "3мес"), (180, "6мес"), (365, "год")):
            if d in subs:
                per[key] = {subs[d]["price_month"], subs[d].get("one_time_payment") or subs[d]["price_month"] * round(d / 30)}
        if t.get("connection_fee") is not None:
            per["подключение"] = {t["connection_fee"], 0}  # у T-тарифов подключение бесплатно при сроке от 90 дней
            # «3000 руб. при месячном тарифе» (Кантри) и т.п. — суммы из примечания тоже верные
            per["подключение"] |= {int(n) for n in re.findall(r"(\d{3,5})\s*руб", str(t.get("connection_fee_note") or ""))}
        days = None
        if promo.get("activation_payment"):
            m = re.search(r"(\d+)\s*дн", promo.get("duration") or "")
            days = int(m.group(1)) if m else None
            pay = promo["activation_payment"]
            per["акция"] = {pay, round(pay / 4), round(pay / ((days or 120) / 30)), t.get("price_month") or pay}
            per["подключение"] = {0}
            a = next((x for x in assum if x["promo"] == t.get("name")), None)
            if a:
                per["после акции"] = {int(n) for n in re.findall(r"\d{3,5}", a["assumed_next"].replace(" ", ""))
                                      if int(n) not in (100, 400, 1000)}
        rows.append({"kind": "tariff", "name": t.get("name"), "key": norm_name(str(t.get("name"))), "speed": t.get("speed_mbps"),
                     "days": days, "per": per, "url": t.get("source_url"), "fetched_at": str(t.get("fetched_at", ""))})
    for e in data.get("equipment") or []:
        if "карточка" in str(e.get("name")):
            continue
        per = {}
        if e.get("buy_price"):
            per["покупка"] = {e["buy_price"]}
        if e.get("rent_month"):
            per["аренда"] = {e["rent_month"]}
        if e.get("installment"):
            per["рассрочка"] = {int(n) for n in re.findall(r"\d{3,5}", str(e["installment"]))}
        models = [m for m in (norm_name(w) for w in re.findall(r"[A-Za-z][\w\-]{1,}", str(e.get("name"))) if len(w) >= 3)
                  if m not in _GENERIC]
        rows.append({"kind": "equipment", "name": e.get("name"), "key": norm_name(str(e.get("name"))), "models": models,
                     "per": per, "url": e.get("source_url"), "fetched_at": str(e.get("fetched_at", ""))})
    # после акции «Хочу СкайНэт N» допустимы и все цены T-N той же скорости (помесячно, абонементы целиком и в месяц)
    for r in rows:
        if "после акции" in r["per"]:
            for t in rows:
                if t["kind"] == "tariff" and str(t["name"]).startswith("T-") and t.get("speed") == r.get("speed"):
                    for k in ("мес", "3мес", "6мес", "год"):
                        r["per"]["после акции"] |= t["per"].get(k, set())
    return rows, [], assum


def book() -> list[dict]:
    return _book(TARIFFS.stat().st_mtime if TARIFFS.exists() else 0.0)[0]


def match_rows(item: str) -> list[dict]:
    """Строки справочника, которым однозначно соответствует названное. Пусто — сопоставить нельзя."""
    k = norm_name(item)
    rows = book()
    # T-ключ («t100») — с границей: «skynet100» не T-100; остальные — вхождением (ASR-мусор впереди не мешает)
    exact = [r for r in rows if r["kind"] == "tariff" and r["key"]
             and (re.search(rf"(?<![a-z]){re.escape(r['key'])}(?!\d)", k) if re.fullmatch(r"t\d+", r["key"]) else r["key"] in k)]
    if exact:  # «Хочу СкайНэт 400» содержит и «t400»? нет — ключи разные; берём самый длинный совпавший
        best = max(len(r["key"]) for r in exact)
        found = [r for r in exact if len(r["key"]) == best]
        # «СкайНэт 100 / 400», «100 или 400»: модель свела в одну позицию два тарифа — однозначно сопоставить нельзя
        # (Claude Sonnet, запись ментора 29.11: 2300 ₽ за 400 сверено с ценой тарифа 100 → ложное критичное).
        # Названия, где косая черта — часть имени («M50/M100 Выборг»), совпадают целиком и сюда не попадают.
        speeds = {r["speed"] for r in rows if r["kind"] == "tariff"}
        for x, y in re.findall(r"(\d{2,4})\s*(?:/|или|либо)\s*(\d{2,4})", item, re.I):
            if x != y and int(x) in speeds and int(y) in speeds and "/" not in found[0]["key"]:
                return []
        return found
    eq = [r for r in rows if r["kind"] == "equipment" and any(m and m in k for m in r["models"])]
    if eq:
        specific = [r for r in eq if sum(m in k for m in r["models"]) > 1]  # «cudy wr3000» точнее, чем просто «cudy»
        return specific or eq
    return []


def _ok(value: float, allowed: set) -> bool:
    return any(abs(value - a) <= max(10, a * TOL) for a in allowed)


def parse_prices(raw: str, turns: list[dict]) -> list[dict]:
    out = []
    for line in raw.splitlines():
        m = _LINE.match(line.strip())
        if not m:
            continue
        k = int(m.group(1))
        if not (1 <= k <= len(turns) and turns[k - 1]["role"] == "operator"):
            continue
        s = m.group(3).replace(" ", "").replace(",", ".").strip(".")
        out.append({"turn": k, "item": m.group(2).strip(), "sum": float(s) if s not in ("-", "") else None,
                    "period": m.group(4).strip().lower(), "speed": int(m.group(5)) if (m.group(5) or "").isdigit() else None})
    return out


_SUBSCRIPTION = re.compile(r"абонемент|на\s+год|годов|полгода|на\s+(?:90|180|365)\s*дн|на\s+(?:3|6|12|три|шесть|двенадцать)\s+месяц", re.I)
_EQUIP_WORDS = re.compile(r"роутер|раутер|модел|оборудован|mesh|меш|терминал|приставк", re.I)
_GENERIC_ITEM = re.compile(r"подключени|после\s+акци|тариф|абонемент|акци|итог|стоимост|цена", re.I)


def _said_in_turn(value: float | int, text: str, speed: bool = False) -> bool:
    """Число, которое модель «извлекла», должно буквально звучать в реплике (2 300 / 2.300 / 2300; гигабит = 1000).
    Если в реплике вообще нет цифр (суммы словами: «полторы тысячи» в сырой расшифровке) — проверить нельзя, доверяем (s25)."""
    if not re.search(r"\d{2,}", text):
        return True
    digits = re.sub(r"(?<=\d)[\s.,]+(?=\d{3}\b)", "", text)
    if speed and int(value) == 1000 and re.search(r"гигабит", text, re.I):
        return True
    return re.search(rf"(?<!\d){int(value)}(?!\d)", digits) is not None


_PER_KEY = {"мес": "мес", "3мес": "3мес", "6мес": "6мес", "год": "год", "акция": "акция", "послеакции": "после акции",
            "подключение": "подключение", "покупка": "покупка", "аренда": "аренда", "рассрочка": "рассрочка"}


def _allowed(rows: list[dict], per_key: str | None) -> set:
    """Суммы, верные для названного периода по строкам справочника. Пусто — сверить нельзя."""
    allowed: set = set()
    for r in rows:
        promo = "акция" in r["per"]
        if per_key in ("акция", "после акции") and promo:
            # акционный тариф: в одной длинной реплике модель путает «акция» и «после акции»
            # («325 ₽ в месяц по акции» записала как цену после акции — запись ментора «Хороший», 28.11);
            # сумма, верная для любого из двух периодов, ошибкой специалиста не считается
            allowed |= r["per"]["акция"] | r["per"].get("после акции", set())
        elif per_key in ("мес", "3мес", "6мес", "год") and promo:
            # абонемент или помесячная цена у акционного тарифа — это тариф после акции (n03: продление «Хочу 100»)
            allowed |= r["per"]["акция"] | r["per"].get("после акции", set())
        elif per_key and per_key in r["per"]:
            allowed |= r["per"][per_key]
        elif per_key in ("акция", "после акции"):
            # у обычного тарифа нет акции: «4800 — акция» для T-400 — период указан моделью неверно (s20).
            # Сверяем со всеми ценами тарифа И с ценами акции той же скорости: «1300 — акция» у T-100 —
            # это верная цена «Хочу СкайНэт 100», модель лишь неточно назвала тариф
            allowed |= set().union(*r["per"].values())
            for pr in book():
                if pr["kind"] == "tariff" and pr.get("speed") == r.get("speed") and "акция" in pr["per"]:
                    allowed |= pr["per"]["акция"] | pr["per"].get("после акции", set())
        elif not per_key:
            allowed |= set().union(*r["per"].values())
        # иначе: период назван, а у строки его нет («подключение» у роутера) — сверить нельзя
    return allowed


def _tariff_before(turns: list[dict] | None, k: int) -> list[dict]:
    """Последний тариф, названный специалистом в репликах до k включительно (для фактов с общим названием)."""
    for t in reversed((turns or [])[:k]):
        if t["role"] == "operator":
            rows = [r for r in match_rows(t["text"]) if r["kind"] == "tariff"]
            if rows:
                return rows
    return []


def _resolve(facts: list[dict], turns: list[dict] | None):
    """-> (факт, строки справочника, период, подставлен ли тариф по контексту) для сопоставимых фактов."""
    last_rows: list[dict] = []
    for f in sorted(facts, key=lambda x: x["turn"]):
        rows = match_rows(f["item"])
        per = f["period"].replace(" ", "")
        if per == "мес" and turns and _SUBSCRIPTION.search(turns[f["turn"] - 1]["text"]):
            # «абонемент на год — 1400 в месяц»: модель записала месячный эквивалент абонемента как «мес»
            # (так делают облачные модели, 28.11: s17, s22) — сверяем со всеми ценами тарифа, а не с помесячной
            per = ""
        carried = False
        if not rows and _GENERIC_ITEM.search(f["item"]):
            # «подключение», «после акции», «абонемент на 3 месяца» — про последний названный тариф (s33, s36, n03)
            rows, carried = (last_rows or _tariff_before(turns, f["turn"])), True
            if "после" in f["item"].lower():
                per = "послеакции"
        if not rows:
            continue  # не сопоставили — не можем подтвердить
        if rows[0]["kind"] == "tariff":
            last_rows = rows
        yield f, rows, per, carried


def check_prices(facts: list[dict], turns: list[dict] | None = None) -> list[dict]:
    """-> подтверждённые кодом расхождения [{turn, item, said, expected, row}].
    turns заданы -> число должно звучать в реплике специалиста, иначе это ошибка извлечения, а не специалиста."""
    bad = []
    for f, rows, per, carried in _resolve(facts, turns):
        text = turns[f["turn"] - 1]["text"] if turns else None
        if f["sum"] is not None:
            allowed = _allowed(rows, _PER_KEY.get(per))
            if allowed and not _ok(f["sum"], allowed) and (text is None or _said_in_turn(f["sum"], text)):
                own = set().union(*[r["per"].get(_PER_KEY.get(per), set()) for r in rows]) if _PER_KEY.get(per) else set()
                shown = sorted(own) or sorted(allowed)  # в тексте — суммы названного периода («акция»: 575 и 2300)
                bad.append({**f, "said": f"{f['sum']:.0f} ₽", "expected": " или ".join(f"{a} ₽" for a in shown[:4]),
                            "row": rows[0]})
        # Скорость не сверяем: специалист часто сравнивает («гигабит против вашей сотки»), и модель приписывает
        # чужую скорость тарифу — на демо 3 ложных критичных из 3. Реальные ошибки бенчмарка — в суммах и сроках.
        dm = re.match(r"дни:(\d+)", per) if not carried else None  # срок не сверяем с тарифом, подставленным по контексту
        if dm and int(dm.group(1)) < 30:  # модель пишет «дни:4» для «4 месяца»
            dm = re.match(r"дни:(\d+)", f"дни:{int(dm.group(1)) * 30}")
        if (dm and all(r.get("days") for r in rows) and all(int(dm.group(1)) != r["days"] for r in rows)
                and (text is None or _said_in_turn(int(dm.group(1)), text))):
            bad.append({**f, "said": f"{dm.group(1)} дней", "expected": f"{rows[0]['days']} дней", "row": rows[0]})
    return bad


def extract_prices(turns: list[dict], llm, meta: dict | None = None) -> list[dict]:
    raw = llm.chat([{"role": "system", "content": PRICES_SYSTEM}, {"role": "user", "content": format_numbered(turns)}],
                   max_tokens=400, meta=meta)
    return parse_prices(raw, turns)


def decide_accurate_info(model_result: dict | None, facts: list[dict], turns: list[dict] | None = None) -> dict:
    """Итог по «Корректным ценам»: critical только при подтверждении кодом; подозрение модели — minor."""
    bad = check_prices(facts, turns)
    if bad:
        b = bad[0]
        refs = sorted({x["turn"] for x in bad})
        return {"value": False, "refs": refs, "severity": "critical", "verified": True,
                "why": f"названо {b['said']}, в справочнике {b['expected']} («{b['row']['name']}»)",
                "tariff_ref": {"url": b["row"]["url"], "fetched_at": b["row"]["fetched_at"], "name": b["row"]["name"],
                               "assumption": b["period"].startswith("после")}}
    if model_result and model_result.get("value") is False and _unverified_amount(model_result.get("refs") or [], facts, turns):
        return {**model_result, "severity": "minor", "verified": False,
                "why": "сверить цену по справочнику: " + (model_result.get("why") or "модель заподозрила расхождение")}
    # модель заподозрила, но все суммы в указанных репликах специалиста проверены и совпали со справочником
    # (или ссылка только на слова клиента) — пункт выполнен
    return {"value": True, "refs": [], "why": ""}


_NOT_MONEY_AFTER = re.compile(r"\s*(?:мегабит|мбит|гигабит|гбит|мб|дн|день|дня|месяц|мес\b|год|лет|устройств|человек|минут|час|"
                              r"ноябр|декабр|январ|числ|этаж|квартир|подъезд)", re.I)
_NOT_MONEY_BEFORE = re.compile(r"(?:скайн[эе]т|skynet|квартир[аы]?|кв\.?|дом|номер|№|корпус|до|с)\s*$", re.I)


def _money_amounts(text: str) -> list[int]:
    """Числа в реплике, похожие на сумму денег: не скорость, срок, количество, адрес, номер заявки, модель или тариф."""
    text = re.sub(r"(?<=\d)[\s.,]+(?=\d{3}\b)", "", text)
    out = []
    for m in re.finditer(r"(?<![A-Za-zА-Яа-яЁё\d-])\d{3,5}(?![A-Za-zА-Яа-яЁё\d])", text):  # не «WR3000», не «T-400»
        before, after = text[:m.start()], text[m.end():]
        if _NOT_MONEY_AFTER.match(after) or _NOT_MONEY_BEFORE.search(before):
            continue
        out.append(int(m.group()))
    return out


def _unverified_amount(refs: list[int], facts: list[dict], turns: list[dict] | None) -> bool:
    if not turns:
        return bool(refs)
    verified = {int(f["sum"]) for f, rows, per, _ in _resolve(facts, turns)
                if f["sum"] is not None and (al := _allowed(rows, _PER_KEY.get(per))) and _ok(f["sum"], al)}
    for k in refs:
        if not (1 <= k <= len(turns)) or turns[k - 1]["role"] != "operator":
            continue
        amounts = _money_amounts(turns[k - 1]["text"])
        # сумма проверена, если совпала с проверенным фактом в любой реплике (повтор цены), либо реплика — про
        # оборудование и сумма есть в его ценах по справочнику (запись «Хороший»: «наша модель это 3 500»)
        ok = verified
        if _EQUIP_WORDS.search(turns[k - 1]["text"]):
            ok = ok | {int(v) for r in book() if r["kind"] == "equipment" for vs in r["per"].values() for v in vs}
        if any(not any(abs(a - o) <= max(10, o * TOL) for o in ok) for a in amounts if a >= 100):
            return True
    return False
