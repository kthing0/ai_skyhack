from eval import sales_bench

SAMPLE = """### s01 | цена после акции позже | fail: price_after_promo, question_answered | na: objections | flag: - | pairs: 6>10 money; 2>3 terms | trap: late_answer_pdf
Оператор: Добрый день, SkyNet, Ольга.
Клиент: Есть подключение в доме?
Оператор: Мы про дом восемь на Лесной?
Клиент: Да.
Оператор: Хочу СкайНэт 400.
Клиент: А после акции сколько?
Оператор: Оформим заявку.
Клиент: Хорошо.
Оператор: Заявка оформлена.
Оператор: После акции 1700. Всего доброго!

### s13 | образцовый | fail: - | na: objections, price_after_promo | flag: no_order | pairs: - | trap: -
Оператор: Добрый день, SkyNet.
Клиент: Подумаю."""


def test_build_and_labels(tmp_path, monkeypatch):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "01.txt").write_text(SAMPLE, encoding="utf-8")
    monkeypatch.setattr(sales_bench, "SRC", tmp_path / "src")
    monkeypatch.setattr(sales_bench, "OUT", tmp_path / "out.jsonl")
    rows = sales_bench.build()
    a, b = rows
    assert a["labels"]["price_after_promo"] is False and a["labels"]["question_answered"] is False
    assert a["labels"]["objections"] == "na" and a["labels"]["address"] is True and a["labels"]["no_order"] is False
    assert a["pairs"] == [{"q": 6, "a": 10, "topic": "money"}, {"q": 2, "a": 3, "topic": "terms"}]
    assert sales_bench.gold_problem_pairs(a) == {6}
    assert a["split"] == "dev" and b["split"] == "test"
    assert b["labels"]["no_order"] is True and b["pairs"] == [] and b["labels"]["price_after_promo"] == "na"
    assert sales_bench.score_from_labels(a["labels"], sales_bench.load_checklist()) == 3.0
