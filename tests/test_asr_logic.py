"""Логика ASR без модели: нормализация терминов SkyNet, поиск выпавшей речи, склейка с исходным текстом."""
from app.asr import _merge, _Seg, _uncovered, normalize_terms


def test_normalize_terms():
    assert normalize_terms("хочу скаймять 100 мегабит") == "Хочу СкайНэт 100 мегабит"
    assert normalize_terms("компания скай нет") == "компания СкайНэт"
    assert normalize_terms("переходит на ти -400") == "переходит на T-400"
    assert normalize_terms("роутер QD за 3500") == "роутер Cudy за 3500"
    assert normalize_terms("тихо, нет, давайте") == "тихо, нет, давайте"  # обычные слова не трогаем
    assert normalize_terms("скайнэт и SkyNet") == "СкайНэт и SkyNet"


def test_uncovered_finds_dropped_speech():
    regions = [(0.0, 10.0), (12.0, 40.0)]
    segs = [_Seg(0.2, 9.8, "привет"), _Seg(12.1, 14.0, "спасибо"), _Seg(36.0, 39.9, "всего доброго")]
    gaps = _uncovered(regions, segs)
    assert gaps == [(14.3, 35.7)]  # выпавшая речь 14–36 с (как резюме в записи ментора)
    assert _uncovered([(0, 1.0)], []) == []  # короче 1,5 с — не считаем


def test_merge_keeps_raw():
    m = _merge([{"role": "client", "text": "Хочу СкайНэт", "raw": "хочу скаймять", "start": 0, "end": 1},
                {"role": "client", "text": "100 мегабит", "start": 1, "end": 2}])
    assert m[0]["text"] == "Хочу СкайНэт 100 мегабит" and m[0]["raw"] == "хочу скаймять 100 мегабит"


def test_normalize_numbers_from_whisper():
    from app.asr import normalize_terms
    assert normalize_terms("переходит на T -400 1 -700 рублей в месяц") == "переходит на T-400 1700 рублей в месяц"
    assert normalize_terms("Cudy WR -3000 за 3 -500 рублей") == "Cudy WR3000 за 3500 рублей"  # модель роутера слитно (29.11)
    assert normalize_terms("становится Т -100 -850 рублей") == "становится T-100 — 850 рублей"
    assert normalize_terms("Хочу СкайНэт 100 -1300 рублей") == "Хочу СкайНэт 100 — 1300 рублей"
    assert normalize_terms("бэкслыш Хочу СкайНэт -400 У сына") == "Хочу СкайНэт 400 У сына"
    assert normalize_terms("с 10 до 14 или с 14 до 18") == "с 10 до 14 или с 14 до 18"


def test_gigaam_tokens_to_words(monkeypatch):
    from types import SimpleNamespace as NS
    import numpy as np
    from app import asr
    toks = [" раз", "ов", "ый", " ", "плат", "ёж", " 2", " ", "30", "0", "₽", " и", " 1", "2", "0", " д", "ней"]
    ts = [0.1 * k for k in range(len(toks))]
    monkeypatch.setattr(asr, "_gigaam", lambda: NS(recognize=lambda a, sample_rate: NS(tokens=toks, timestamps=ts)))
    segs = asr._gigaam_raw(np.zeros(asr.SR * 3, dtype=np.float32), vad=False)
    assert [w.word for w in segs[0].words] == ["разовый", "платёж", "2300 рублей", "и", "120", "дней"]
    assert segs[0].words[0].start < segs[0].words[-1].end


def test_cli_entrypoints_start():
    """Скрипты конвейера запускаются (пойман 28.11: локальный import os ломал process_calls до разбора аргументов)."""
    import subprocess
    import sys
    for mod in ("scripts.process_calls", "eval.sales_bench"):
        r = subprocess.run([sys.executable, "-m", mod, "--help"], capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, (mod, r.stderr[-500:])


def test_no_external_requests_config():
    """Продукт работает в контуре: телеметрия Streamlit выключена, compose не подставляет localhost из .env в контейнер."""
    import tomllib
    from pathlib import Path
    cfg = tomllib.loads(Path(".streamlit/config.toml").read_text(encoding="utf-8"))
    assert cfg["browser"]["gatherUsageStats"] is False
    compose = Path("docker-compose.yml").read_text(encoding="utf-8")
    assert "${LLM_BASE_URL" not in compose


def test_reconcile_street_from_operator_channel():
    from app.asr import reconcile_addresses
    turns = [{"role": "client", "text": "Адрес, пестовая улица,"}, {"role": "client", "text": "дом 52,"},
             {"role": "operator", "text": "По адресу тестовая 52, квартира 67 у вас будет подключение"},
             {"role": "client", "text": "Мы на Ленинском живём"}]
    out = reconcile_addresses(turns)
    assert out[0]["text"] == "Адрес, Тестовая улица," and out[0]["raw"] == "Адрес, пестовая улица,"
    assert out[3]["text"] == "Мы на Ленинском живём"          # непохожее слово не трогаем
    far = [{"role": "client", "text": "улица Савушкина, дом 104"}, {"role": "operator", "text": "Савушкина 104, верно?"}]
    assert reconcile_addresses(far) == far                    # совпадает — без изменений


def test_verify_words_second_engine(monkeypatch):
    from types import SimpleNamespace as NS
    import numpy as np
    from app import asr
    seg = asr._Seg(0.0, 1.0, "Несчатка.")
    seg.words = [("Несчатка.", 0.0, 1.0, 0.61)]
    monkeypatch.setattr(asr, "_gigaam", lambda: NS(recognize=lambda a, sample_rate: NS(text="Десятка.")))
    asr.verify_words(np.zeros(asr.SR * 2, dtype=np.float32), [seg], st := {})
    assert seg.text == "Десятка." and seg.raw == "Несчатка." and st["words_fixed"] == 1
    seg = asr._Seg(0.0, 1.0, "Кравцова.")
    seg.words = [("Кравцова.", 0.0, 1.0, 0.5)]
    monkeypatch.setattr(asr, "_gigaam", lambda: NS(recognize=lambda a, sample_rate: NS(text="Кравцева.")))
    asr.verify_words(np.zeros(asr.SR * 2, dtype=np.float32), [seg], {})
    assert seg.text == "Кравцова."                      # фамилию не трогаем
    assert asr._known("акционных") and asr._known("например") and not asr._known("несчатка")


def test_verify_words_span_replacement(monkeypatch):
    from types import SimpleNamespace as NS
    import numpy as np
    from app import asr
    seg = asr._Seg(0.0, 1.0, "Трож целиком. По")
    seg.words = [("Трож", 0.0, 0.3, 0.4), ("целиком.", 0.3, 0.6, 0.7), ("По", 0.6, 0.8, 0.5)]
    monkeypatch.setattr(asr, "_gigaam", lambda: NS(recognize=lambda a, sample_rate: NS(text="Ростелекомом. По")))
    asr.verify_words(np.zeros(asr.SR * 2, dtype=np.float32), [seg], {})
    assert seg.text == "Ростелекомом. По" and seg.raw == "Трож целиком. По"


def test_equipment_terms():
    from app.asr import normalize_terms as n
    assert n("роутер qdwr 3000 с настройкой") == "роутер Cudy WR3000 с настройкой"
    assert n("у вас тендо ac 6?") == "у вас Tenda AC6?"
    assert n("Раутер свой, кинетик") == "Роутер свой, Keenetic"
    assert n("по проводу 3000 рублей") == "по проводу 3000 рублей"
