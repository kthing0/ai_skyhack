"""«Корректные цены»: сверка кодом (без LLM) на ловушках бенчмарка и записях ментора."""
import pytest

from app.price_check import check_prices, decide_accurate_info, match_rows, parse_prices

F = lambda item, s, period, speed=None: {"turn": 5, "item": item, "sum": s, "period": period, "speed": speed}

CASES = [
    ("s07: Хочу 400 за 1300 вместо 2300", F("Хочу СкайНэт 400", 1300, "акция"), True),
    ("верно: Хочу 400 — 2300", F("Хочу СкайНэт 400", 2300, "акция", 400), False),
    ("верно: акция 2300/4 = 575 в месяц", F("Хочу СкайНэт 400", 575, "акция"), False),
    ("s28: T-100 помесячно 750 вместо 850", F("T-100", 750, "мес"), True),
    ("верно: T-100 полгода по 750", F("T-100", 750, "6мес"), False),
    ("ментор: после акции 2400 за 3 мес", F("Хочу СкайНэт 100", 2400, "после акции"), False),
    ("s36: после акции 1200 вместо 1700", F("Хочу СкайНэт 400", 1200, "после акции"), True),
    ("верно: T-400 после акции 1700", F("T-400", 1700, "после акции"), False),
    ("s18: роутер Cudy 2500 вместо 3500", F("роутер Cudy WR3000", 2500, "покупка"), True),
    ("верно: ASR «QD» 3500", F("роутер QD", 3500, "покупка"), False),
    ("s33: подключение 250 на акции", F("Хочу СкайНэт 100", 250, "подключение"), True),
    ("s24: Хочу 1000 на 120 дней вместо 100", F("Хочу СкайНэт 1000", None, "дни:120"), True),
    ("не сопоставлено: «роутер» 2500 — не подтверждаем", F("роутер", 2500, "покупка"), False),
]


@pytest.mark.parametrize("name,fact,mismatch", CASES, ids=[c[0] for c in CASES])
def test_check(name, fact, mismatch):
    assert bool(check_prices([fact])) is mismatch


def test_asr_names():
    assert [r["name"] for r in match_rows("ТИ -400")] == ["T-400"]
    assert [r["name"] for r in match_rows("T-1000")] == ["T-1000"]  # не T-100
    assert match_rows("Wi-Fi роутер") == []  # общие слова — не модель


def test_decide_severity():
    turns = [{"role": "operator", "text": "x"}] * 6
    facts = parse_prices("5 | Хочу СкайНэт 400 | 1300 | акция | -", turns)
    r = decide_accurate_info({"value": True, "refs": [], "why": ""}, facts)
    assert r["value"] is False and r["severity"] == "critical" and r["verified"] and r["tariff_ref"]["url"].startswith("https://")
    r = decide_accurate_info({"value": False, "refs": [3], "why": "что-то не так"}, [])
    assert r["severity"] == "minor" and r["why"].startswith("сверить цену по справочнику") and not r["verified"]
    assert decide_accurate_info({"value": True, "refs": [], "why": ""}, [])["value"] is True


def test_period_not_in_row_is_not_confirmed():
    # «Хороший» (запись ментора): модель приписала акционные 1300 ₽ тарифу T-100, у которого нет периода «акция»
    assert check_prices([F("T-100", 1300, "акция")]) == []


def test_number_must_be_said_and_kantri_pro():
    from app.price_check import _said_in_turn
    turns = [{"role": "operator", "text": "Хочу СкайНэт 1000 гигабит, стрим не просядет"}]
    f = {"turn": 1, "item": "T-1000", "sum": None, "period": "-", "speed": 100}
    assert check_prices([f], turns) == []  # «100» в реплике нет — ошибка извлечения, не специалиста
    assert _said_in_turn(2300, "разовый платёж 2 .300 рублей") and _said_in_turn(1000, "гигабит", speed=True)
    assert [r["name"] for r in match_rows("Кантри Про")] == ["Кантри Pro"]
    t2 = [{"role": "operator", "text": "советую Кантри Про 600 мегабит, помесячно 3800"}]
    assert check_prices([{"turn": 1, "item": "Кантри Про", "sum": 3800, "period": "мес", "speed": 600}], t2) == []


def test_skynet_without_khochu_and_word_boundaries():
    assert [r["name"] for r in match_rows("СкайНэт 100")] == ["Хочу СкайНэт 100"]  # не T-100
    assert [r["name"] for r in match_rows("T-100")] == ["T-100"]
    # «4 месяца» модель пишет как «дни:4» — это 120 дней, совпадает с акцией
    assert check_prices([F("Хочу СкайНэт 100", None, "дни:4")]) == []


def test_minor_only_for_unverified_amounts():
    turns = [{"role": "client", "text": "А сколько вы говорите, 300?"},
             {"role": "operator", "text": "Наша модель роутера Cudy WR3000 — 3 500 рублей."}]
    facts = [{"turn": 2, "item": "роутер Cudy WR3000", "sum": 3500, "period": "покупка", "speed": None}]
    model = {"value": False, "refs": [1, 2], "why": "клиент назвал 300, специалист верно 3500"}
    assert decide_accurate_info(model, facts, turns)["value"] is True  # «Хороший»: всё проверено — без минора
    turns2 = [turns[0], {"role": "operator", "text": "Наша модель роутера — 3 300 рублей."}]  # такой цены нет в справочнике
    facts2 = [{"turn": 2, "item": "роутер", "sum": 3300, "period": "покупка", "speed": None}]  # не сопоставлен
    assert decide_accurate_info(model, facts2, turns2)["severity"] == "minor"


def test_equipment_price_repeated_without_model_name():
    turns = [{"role": "client", "text": "А сколько вы говорите, 300?"},
             {"role": "operator", "text": "Да, наша модель это 3 500, роутер можем взять с собой."}]
    model = {"value": False, "refs": [1, 2], "why": "клиент назвал 300"}
    assert decide_accurate_info(model, [], turns)["value"] is True
    turns[1]["text"] = "Да, наша модель это 3 300, роутер можем взять с собой."
    assert decide_accurate_info(model, [], turns)["severity"] == "minor"


def T(k, item, s, period):
    return {"turn": k, "item": item, "sum": s, "period": period, "speed": None}


def test_v10_diagnosis_cases():
    op = lambda text: {"role": "operator", "text": text}
    # s20: модель приписала «акцию» обычному T-400 — сверяем со всеми ценами тарифа, 800 «после акции» неверно
    assert check_prices([T(1, "T-400", 800, "после акции")], [op("T-400 после акции 800 рублей")])
    # ментор «Хороший»: «1300 — акция» у T-100 — это верная цена «Хочу СкайНэт 100»
    assert check_prices([T(1, "T-100", 1300, "акция")], [op("1300 рублей на 120 дней")]) == []
    # s36: общее название («после акции») относим к последнему названному тарифу
    turns = [op("Хочу СкайНэт 400 — 2300 рублей за 120 дней"), op("после акции 1200 в месяц")]
    assert check_prices([T(1, "Хочу СкайНэт 400", 2300, "акция"), T(2, "после акции", 1200, "мес")], turns)
    turns[1] = op("после акции 1700 в месяц")
    assert check_prices([T(1, "Хочу СкайНэт 400", 2300, "акция"), T(2, "после акции", 1700, "мес")], turns) == []
    # s25: в сырой расшифровке сумма словами — проверка «число звучит в реплике» не применяется
    assert check_prices([T(1, "СкайНэт 100", 1500, "акция")], [op("полторы тысячи за сто двадцать дней")])
    # Кантри: 3000 за подключение при месячном тарифе — по примечанию справочника верно
    assert check_prices([T(1, "Кантри 1000", 3000, "подключение")], [op("подключение 3000 рублей")]) == []


def test_parse_prices_tolerates_junk_speed():
    turns = [{"role": "operator", "text": "x"}] * 9
    rows = parse_prices("7 | Хочу СкайНэт 400 | 1300 | акция | ->\n9 | роутер Cudy WR3000 | 3500 | покупка | -", turns)
    assert [(r["turn"], r["sum"], r["speed"]) for r in rows] == [(7, 1300.0, None), (9, 3500.0, None)]


def test_promo_and_after_promo_confusion_is_not_an_error():
    op = {"role": "operator", "text": "1300 рублей за 4 месяца, это 325 в месяц, потом 750 при полугодовом абонементе"}
    assert check_prices([T(1, "СкайНэт 100", 325, "после акции")], [op]) == []  # «Хороший»
    assert check_prices([T(1, "СкайНэт 100", 1300, "акция")], [op]) == []
    bad = {"role": "operator", "text": "после акции 1200 в месяц"}
    assert check_prices([T(1, "Хочу СкайНэт 400", 1200, "после акции")], [bad])  # s36 по-прежнему ошибка


def test_context_and_short_lines():
    op = lambda text: {"role": "operator", "text": text}
    turns = [op("ваша акция Backslash Hочу СкайНэт 100 заканчивается 4 декабря"),
             op("продление абонементом на 3 месяца 2400 рублей, это 800 в месяц, на полгода 4500")]
    facts = parse_prices("2 | абонемент на 3 месяца | 2400 | 3мес\n2 | абонемент на полгода | 4500 | акция", turns)
    assert len(facts) == 2  # строки без поля скорости (n03)
    assert check_prices(facts, turns) == []
    assert [r["name"] for r in match_rows("бэкслыш Хочу СкайНэт 400")] == ["Хочу СкайНэт 400"]  # s07 демо
    turns[1] = op("продление абонементом на 3 месяца 2900 рублей")
    assert check_prices(parse_prices("2 | абонемент на 3 месяца | 2900 | 3мес", turns), turns)


def test_money_amounts_skip_speed_days_addresses():
    from app.price_check import _money_amounts
    t = "100 мегабит вам подойдет, акция 1300 на 120 дней, это по 325 рублей, Хочу СкайНэт 400, квартира 112, заявка номер 70420"
    assert _money_amounts(t) == [1300, 325]


def test_subscription_monthly_equivalent_is_not_plain_monthly():
    op = lambda text: {"role": "operator", "text": text}
    t = [op("Есть вариант дешевле — Кантри: абонемент на год 16800, это 1400 в месяц.")]
    assert check_prices([T(1, "Кантри", 1400, "мес")], t) == []                    # s17 (облачная модель)
    t = [op("После акции можно перейти на абонемент T-400 на год — 10200 рублей, это 850 в месяц.")]
    assert check_prices([T(1, "T-400", 850, "мес")], t) == []                      # s22
    t = [op("Помесячно он стоит 750 рублей, подключение 250 рублей.")]
    assert check_prices([T(1, "T-100", 750, "мес")], t)                             # s28: ошибка остаётся


def test_two_tariffs_in_one_item_are_ambiguous():
    from app.price_check import match_rows, check_prices
    assert match_rows("СкайНэт 100 / 400 (акционный абонемент)") == []
    assert match_rows("Хочу СкайНэт 100 или 400") == []
    assert [r["name"] for r in match_rows("Хочу СкайНэт 400")] == ["Хочу СкайНэт 400"]
    assert match_rows("M50/M100 Выборг")  # косая черта в самом названии тарифа
    turns = [{"role": "operator", "text": "Тариф 400 мегабит, акционный абонемент 2300 на 120 дней"}]
    facts = [{"turn": 1, "item": "СкайНэт 100 / 400", "sum": 2300.0, "period": "акция", "speed": 400}]
    assert check_prices(facts, turns) == []
