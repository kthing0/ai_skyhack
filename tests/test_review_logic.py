from app.review import build_findings, load_checklist, pair_severity, parse_review_lines
from tests.conftest import make_call

CL = load_checklist()
TURNS = make_call()["turns"]


def test_parse_lines_with_na():
    r = parse_review_lines("greeting 1 1\naddress 0 - адрес не уточнён\nobjections na -\n- no_order: 1 | 8 | ушёл подумать")
    assert r["greeting"]["v"] is True and r["greeting"]["t"] == ["1"]
    assert r["address"]["v"] is False and r["address"]["why"] == "адрес не уточнён"
    assert r["objections"]["v"] == "na"
    assert r["no_order"]["v"] is True


def test_pair_matrix():
    # вопрос [6] о деньгах, ответ [10]: 4 реплики, между ними попытка оформить заявку -> critical
    sev, det = pair_severity({"q": 6, "a": 10, "topic": "money"}, TURNS)
    assert sev == "critical" and det["kind"] == "late" and det["closed_before_answer"]
    assert det["lag_turns"] == 4 and det["lag_sec"] == 27.0
    # ответ сразу -> не замечание
    assert pair_severity({"q": 2, "a": 3, "topic": "terms"}, TURNS)[0] is None
    # без ответа: деньги critical, прочее minor
    assert pair_severity({"q": 6, "a": None, "topic": "money"}, TURNS)[0] == "critical"
    q_turns = [dict(t) for t in TURNS]
    q_turns[1]["text"] = "А можно свой роутер?"
    assert pair_severity({"q": 2, "a": None, "topic": "other"}, q_turns)[0] == "minor"
    assert pair_severity({"q": 2, "a": None, "topic": "other"}, TURNS)[0] is None  # «Хотим подключить интернет.» — не вопрос


def test_build_findings_quotes_from_code_and_na():
    results = {i["id"]: {"value": True, "refs": [], "why": ""} for i in CL["items"] if i.get("kind") in ("check", "flag", None)}
    results["objections"] = {"value": "na", "refs": [], "why": ""}
    results["no_order"] = {"value": False, "refs": [], "why": ""}
    results["closing"] = {"value": False, "refs": [10], "why": "нет итога"}
    findings, na, flags = build_findings(results, [{"q": 6, "a": 10, "topic": "money", "gist": "цена после акции"}],
                                         CL, TURNS, {"url": "u", "fetched_at": "2026-11-27"})
    assert na == ["objections"] and flags == []
    pair = next(f for f in findings if f["criterion"] == "question_answered")
    assert pair["turns"] == [6, 10] and pair["linked_t"] == 41.0 and pair["severity"] == "critical"
    assert pair["evidence"].startswith("А после акции сколько?")  # цитату подставил код
    assert pair["tariff_ref"]["url"] == "u"
    assert [f["id"] for f in findings] == [f"f{k}" for k in range(1, len(findings) + 1)]


def test_facts_and_price_after_promo_rule():
    from app.review import parse_facts, price_after_promo_rule, short
    raw = "6 | 10 | money | цена после акции\nPROMO 1\nAFTER_PROMO 10\nAGREE 8"
    facts = parse_facts(raw, TURNS)
    assert facts == {"PROMO": 1, "AFTER_PROMO": 10, "AGREE": 8}
    r = price_after_promo_rule(facts, [{"q": 6, "a": 10, "topic": "money"}], TURNS)
    assert r["value"] is False and r["refs"] == [8, 10]  # названа после согласия
    assert price_after_promo_rule({"PROMO": 1, "AFTER_PROMO": 5, "AGREE": 8}, [])["value"] is True
    asked = [dict(t) for t in TURNS] + [{"role": "client", "text": "Ну хорошо, оформляйте.", "start": 45.0, "end": 46.0}]
    assert price_after_promo_rule({"PROMO": 1, "AFTER_PROMO": 10, "AGREE": 11},
                                  [{"q": 6, "a": 10, "topic": "money"}], asked)["why"].startswith("назвал цену после акции только")
    # вопрос клиента НЕ о будущей цене -> не считается «спросил о цене после акции»
    other = [dict(t) for t in TURNS]
    other[5] = {**other[5], "text": "А сколько стоит подключение?"}
    other.append({"role": "client", "text": "Ну хорошо, оформляйте.", "start": 45.0, "end": 46.0})
    assert price_after_promo_rule({"PROMO": 1, "AFTER_PROMO": 10, "AGREE": 11}, [{"q": 6, "a": 10, "topic": "money"}], other)["value"] is True
    assert price_after_promo_rule({"PROMO": 0}, [])["value"] == "na"
    assert price_after_promo_rule({}, []) is None
    assert parse_facts("AFTER_PROMO 2", TURNS)["AFTER_PROMO"] is None  # реплика 2 — клиент, факт отброшен
    assert short("слово " * 40).endswith("…") and len(short("слово " * 40)) <= 111


def test_relevant_tariffs_normalization():
    from app.review import _norm, relevant_tariffs
    assert _norm("Т-500") == _norm("T 500") == "t500"  # кириллическая «Т» и латинская T
    assert _norm("Хочу СкайНэт 400") == _norm("хочу скайнет 400")
    txt, refs = relevant_tariffs([{"role": "operator", "text": "Подойдёт Т-500, это 500 мегабит."}])
    assert "T-500" in txt and refs[0]["url"].startswith("https://skynet.ru/")
    txt, refs = relevant_tariffs([{"role": "operator", "text": "По акции Хочу СкайНэт 400 — 2300 рублей на 120 дней."}])
    assert "на сайте не указано" in txt and any(r["assumption"] for r in refs)
    txt, _ = relevant_tariffs([{"role": "client", "text": "Здравствуйте."}])
    assert "не найдено" in txt


def test_future_price_needs_an_amount():
    from app.review import price_after_promo_rule
    turns = [{"role": "operator", "text": "x"}] * 21 + [
        {"role": "operator", "text": "Да, вы 4 месяца используете. Если всё устраивает, переходите на тарифный план."},
        {"role": "client", "text": "Давайте."}]
    r = price_after_promo_rule({"PROMO": 1, "AFTER_PROMO": None, "AGREE": 23}, [], turns)
    assert r["value"] is False  # «4 месяца … тарифный план» — не цена после акции


def test_pair_needs_question_cue():
    turns = [{"role": "operator", "text": "Абонемент на 180 дней — 5400."}, {"role": "client", "text": "Хорошо, давайте абонемент на 180 дней"},
             {"role": "operator", "text": "Записал."}]
    assert pair_severity({"q": 2, "a": None, "topic": "money"}, turns)[0] is None  # согласие, а не вопрос
    turns[1]["text"] = "А после акции сколько будет"
    assert pair_severity({"q": 2, "a": None, "topic": "money"}, turns)[0] == "critical"


def test_price_after_promo_na_when_not_eligible_or_no_agreement():
    from app.review import price_after_promo_rule
    t = [{"role": "operator", "text": "Эта квартира уже подключалась, а акция только для ранее не подключённых квартир."},
         {"role": "client", "text": "Понятно."}]
    assert price_after_promo_rule({"PROMO": 1, "AFTER_PROMO": None, "AGREE": 2}, [], t)["value"] == "na"
    t2 = [{"role": "operator", "text": "Хочу СкайНэт 400, 2300 на 120 дней."}, {"role": "client", "text": "Дорого, подумаю."}]
    # клиент не согласился, а цену после акции так и не назвали — нарушение по определению пункта (правило v9 откатано)
    assert price_after_promo_rule({"PROMO": 1, "AFTER_PROMO": None, "AGREE": None}, [], t2)["value"] is False


def test_after_promo_phrase_potom():
    from app.review import _AFTER_PROMO_PHRASE
    assert _AFTER_PROMO_PHRASE.search("2300 рублей сразу за 120 дней, потом T-400, 1700 в месяц")
    assert _AFTER_PROMO_PHRASE.search("2300 рублей на 120 дней, потом 1700 в месяц")
    assert _AFTER_PROMO_PHRASE.search("две тысячи триста на сто двадцать дней потом тысяча семьсот")
    assert _AFTER_PROMO_PHRASE.search("2300 рублей на 120 дней, после этого — T-400, 1700 рублей в месяц")
    assert not _AFTER_PROMO_PHRASE.search("сейчас 400 мегабит, потом увеличить скорость до 800")


def test_objection_line_parsing():
    from app.review import _OBJ_LINE, _OBJECTION_CUE
    assert _OBJ_LINE.match("8 | игнор").group(2) == "игнор"
    assert _OBJ_LINE.match("6 | Альтернатива (тариф дешевле)").group(2).lower() == "альтернатива"
    assert not _OBJECTION_CUE.search("Кушелевская дорога, 7, корпус 4")
    assert _OBJECTION_CUE.search("ого две триста сразу это для нас дороговато")


def test_objection_act_needs_evidence():
    from app.review import _act_supported
    assert not _act_supported("альтернатива", "ну а роутер у вас есть какой-нибудь")
    assert not _act_supported("перезвон", "ну ладно думайте ещё вопросы есть")
    assert _act_supported("альтернатива", "Понимаю, есть вариант дешевле — T-100, 700 в месяц")
    assert _act_supported("перезвон", "Давайте я перезвоню завтра в 7 вечера")


def test_finding_span_and_hint():
    from app.review import _span, fail_hint, load_checklist
    t = [{"start": k * 5.0, "end": k * 5.0 + 4} for k in range(13)]
    assert _span(t, [4, 8, 10, 12]) == (15.0, 19.0)  # не весь звонок: только первая упомянутая реплика
    assert _span(t, [4, 6]) == (15.0, 29.0)          # соседние реплики (через реплику собеседника) — одна метка
    assert _span(t, []) == (None, None)
    manner = next(i for i in load_checklist("checklists/skynet_mentor.yaml")["items"] if i["id"] == "manner")
    assert fail_hint(manner).startswith("Специалист не ведёт диалог")


def test_explain_replaces_copied_quote():
    from app.review import explain, load_checklist
    manner = next(i for i in load_checklist("checklists/skynet_mentor.yaml")["items"] if i["id"] == "manner")
    q = ["Хорошо, тогда оставляем как есть Также подскажите по качеству от 1 до 10 Все ли стабильно у вас работает"]
    assert explain("Также подскажите по качеству от 1 до 10 Все ли стабильно у вас работает…", manner, q).startswith("Специалист не ведёт")
    assert explain("не уточнил, что смущает клиента", manner, q) == "не уточнил, что смущает клиента"
    assert explain("", manner, q).startswith("Специалист не ведёт")


def test_manner_needs_client_turn_to_react_to():
    from app.review import manner_supported
    calm = [{"role": "client", "text": "Да, здрасьте."}, {"role": "operator", "text": "Хотели напомнить об акции."},
            {"role": "client", "text": "Тогда да, так оставляем."}, {"role": "operator", "text": "Подскажите по качеству от 1 до 10"}]
    assert not manner_supported(calm, [2, 4])  # «Трактовка адреса»: реагировать было не на что
    rude = [{"role": "client", "text": "Ой, 2300 сразу — дороговато"}, {"role": "operator", "text": "Это не ко мне вопрос."}]
    assert manner_supported(rude, [2])         # s05: сомнение клиента проигнорировано


def test_summary_line_with_invented_number_is_dropped():
    from app.review import checked_summary
    turns = [{"text": "по вашей скорости это будет 2 400, оцените от 1 до 10"}, {"text": "Несчатка."}]
    out = checked_summary(["Продление на 3 месяца за 2400 рублей.", "Готовность рекомендовать — оценка 5.",
                           "Клиент согласился."], turns)
    assert out == ["Клиент согласился."] or out == ["Продление на 3 месяца за 2400 рублей.", "Клиент согласился."]


def test_summary_time_with_minutes_is_kept():
    from app.review import checked_summary
    turns = [{"text": "Мастер завтра с 14 до 18, заявка 60418"}]
    assert checked_summary(["Визит завтра 14:00–18:00, заявка 60418."], turns) == ["Визит завтра 14:00–18:00, заявка 60418."]


def test_summary_turn_must_contain_conditions():
    from app.review import is_summary
    assert not is_summary("Ага, все, спасибо тогда за обратную связь Ваш время я отнимаю, хорошего дня, всего доброго")
    assert is_summary("Тогда завтра на 13 .00 вам выставил, оплата за тариф 2 .300, по адресу тестовая 52, квартира 67")
    assert is_summary("Хорошо, тогда анкету составил. Как ранее озвучил, оплата у вас 1300, подключение в 16.00")
    assert is_summary("Итак: Хочу СкайНэт 100, 1300 рублей за 120 дней, мастер в среду с 11 до 14.")


def test_summary_with_asr_time_format():
    from app.review import is_summary
    assert is_summary("В 16 .00. Хорошо, тогда анкету составил Как ранее озвучил, заплата у вас 1300 Платеж вы вносите после работ")


def test_summary_with_callback_agreement():
    from app.review import is_summary
    assert is_summary("адрес Луполова, Полевая, 3 передан на проверку, инженер перезвонит до 4 декабря, остались вопросы?")


def test_after_promo_live_phrasings_v13():
    from app.review import _AFTER_PROMO_PHRASE
    assert _AFTER_PROMO_PHRASE.search("Когда акция закончится, по умолчанию продлевается абонемент на три месяца, это 2400 рублей")
    assert _AFTER_PROMO_PHRASE.search("Дальше по умолчанию абонемент на три месяца, 2850 рублей, это 950 в месяц")
    assert _AFTER_PROMO_PHRASE.search("По умолчанию продлевается абонемент на три месяца, это 2400 рублей")
    assert not _AFTER_PROMO_PHRASE.search("Мастер придёт, дальше всё настроит")


def test_renewal_call_client_asks_first_is_not_a_violation():
    from app.review import price_after_promo_rule, renewal_call
    op = lambda t: {"role": "operator", "text": t}
    cl = lambda t: {"role": "client", "text": t}
    turns = [op("Добрый день, компания SkyNet, меня зовут Ольга. Виктор Сергеевич, верно?"), cl("Да."),
             op("Звоню напомнить: у вас заканчивается акция Хочу СкайНэт 100, она действует до 6 декабря."),
             cl("Да, верно. А что дальше будет?"),
             op("По умолчанию продлевается абонемент на три месяца, это 2400 рублей, 800 в месяц."),
             cl("Давайте на полгода тогда.")]
    assert renewal_call(turns)
    pairs = [{"q": 4, "a": 5, "topic": "money"}]
    assert price_after_promo_rule({"PROMO": 3, "AFTER_PROMO": 5, "AGREE": 6}, pairs, turns)["value"] is True
    # в звонке о подключении то же самое — по-прежнему нарушение (назвал только после вопроса)
    turns[2] = op("Предлагаю акцию Хочу СкайНэт 100: 1300 рублей за 120 дней.")
    assert not renewal_call(turns)
    assert price_after_promo_rule({"PROMO": 3, "AFTER_PROMO": 5, "AGREE": 6}, pairs, turns)["value"] is False


def test_money_answer_must_contain_amount_v13():
    from app.review import is_intro_request, verified_money_answer
    op = lambda t: {"role": "operator", "text": t}
    cl = lambda t: {"role": "client", "text": t}
    turns = [cl("Алло, здравствуйте."), op("Добрый день, SkyNet."),
             cl("Здравствуйте, я хотела бы у вас интернет подключить. Сможете сориентировать?"),
             op("Да, подскажите адрес."), cl("Ну да, вот этот вариант подходит. А что после акции будет?"),
             op("Да, вы 4 месяца используете, если всё устраивает, переходите на тарифный план."),
             cl("Хорошо."), op("Сама оплата у вас за тариф 2300 вносите после работ.")]
    assert is_intro_request(turns, 3)
    assert verified_money_answer(turns, 5, 6) is None          # уклончиво и без суммы; 2300 — не цена после акции
    turns[7] = op("После акции абонемент на три месяца, 2400 рублей.")
    assert verified_money_answer(turns, 5, 6) == 8             # ответ с суммой позже — поздний ответ


def test_pairs_code_rules_v13():
    from app.review import _ACCEPTS_LEAVING, _ASKS_AMOUNT, _DOUBT
    assert not _ASKS_AMOUNT.search("А когда платить эти 1300?")       # о сроке — сумма в ответе не нужна (dev s03)
    assert _ASKS_AMOUNT.search("А потом сколько будет?")
    assert _DOUBT.search("ну короче мы тогда подумаем наверное") and _ACCEPTS_LEAVING.search("ну ладно думайте ещё вопросы есть")


def test_missed_money_question_is_added_by_code():
    from app.review import detect_pairs
    op = lambda t: {"role": "operator", "text": t}
    cl = lambda t: {"role": "client", "text": t}
    turns = [op("Добрый день."), cl("Ну да, этот вариант подходит. А что после акции будет?"),
             op("Вы 4 месяца используете, потом переходите на тарифный план."), cl("Давайте подключим.")]
    fake = type("L", (), {"chat": lambda self, *a, **k: "2 | нет\n4 | нет"})()
    ps = detect_pairs(turns, fake)
    assert [(p["q"], p["a"], p["topic"]) for p in ps] == [(2, None, "money")]


def test_asks_amount_not_why():
    from app.review import _ASKS_AMOUNT
    assert not _ASKS_AMOUNT.search("Понятно. А почему так?")
    assert _ASKS_AMOUNT.search("А почём роутер?")


def test_address_inverted_phrasing_mentor_case():
    from app.review import _ADDR
    for t in ["Мы с вами говорим о первом доме по Пушкина, верно?", "Мы про восьмой дом на Лесной?",
              "Единственное, вот мы с вами именно по 52 дому по улице тестовая Все правильно?", "Улица Пушкина, дом 1"]:
        assert _ADDR.search(t), t
    assert not _ADDR.search("Мастер придёт домой к вам в 13")


def test_summary_completeness_mentor_good_call():
    from app.review import is_summary, summary_gaps
    op = lambda t: {"role": "operator", "text": t}
    cl = lambda t: {"role": "client", "text": t}
    turns = [op("У нас профессиональный роутер стоимостью 3500."), cl("Давайте в 16."),
             op("В 16 .00. Хорошо, тогда анкету составил. Как ранее озвучил, плата у вас 1300, платёж после работ, паспорт не забудьте.")]
    assert is_summary(turns[2]["text"])
    assert summary_gaps(turns, 3) == ["адрес", "оборудование"]   # «Хороший»: неполное резюме (цена 1300 прозвучала)
    turns[2] = op("Итак: Хочу СкайНэт 100, 1300 рублей за 120 дней, роутер Cudy 3500, Дыбенко 25, квартира 3, мастер в среду с 11 до 14.")
    assert summary_gaps(turns, 3) == []
    assert not is_summary("Записал, заявка 60745 Паспорт приготовьте, ждите мастера")   # номер заявки — не сумма


def test_competency_scores_from_findings():
    from app import competency
    from app.review import load_checklist
    cl = load_checklist("checklists/skynet_mentor.yaml")
    call = {"findings": [{"criterion": "summary", "severity": "critical", "status": "pending", "source": "agent"},
                         {"criterion": "client_name", "severity": "minor", "status": "pending", "source": "agent"},
                         {"criterion": "greeting", "severity": "minor", "status": "rejected", "source": "agent"}],
            "na": ["objections"]}
    sc = competency.call_scores(call, cl)
    assert sc["Завершение"]["score"] == 3 and sc["Приветствие"]["score"] == 4   # снятое замечание не учитывается
    assert sc["Возражения"]["score"] is None and sc["Потребности"]["score"] == 5


def test_summary_needs_client_name_per_mentor_script():
    from app.review import summary_gaps
    op = lambda t: {"role": "operator", "text": t}
    cl = lambda t: {"role": "client", "text": t}
    turns = [op("А к вам как можно обращаться?"), cl("Мария."), op("Роутер свой есть?"), cl("Да, гигабитный."),
             op("Завтра на 13.00 вам выставил. Оплата за тариф 2300 после работ. По адресу Тестовая 52, квартира 67.")]
    assert summary_gaps(turns, 5) == ["имя клиента", "оборудование"]      # «Стоимость после акции»
    turns.append(op("Итак, Мария: свой роутер, Хочу СкайНэт 400."))
    assert summary_gaps(turns, 5) == []                                    # резюме разбито на две реплики


def test_after_promo_phrase_dash_and_number_words():
    from app.review import _AFTER_PROMO_PHRASE as P
    assert P.search("Разовый платёж 2300 рублей на 120 дней. После — T-400, 1700 рублей в месяц.")
    assert P.search("один раз тысяча пятьсот рублей, а после ста двадцати дней тариф тэ сто восемьсот пятьдесят в месяц")
    assert not P.search("оплата после проведения работ, картой в личном кабинете")
    assert not P.search("потом сможете увеличить скорость до 800")
