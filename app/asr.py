"""Звонок -> диалог. Подключается, только если в кейсе будут аудиозаписи.

Установка:  uv pip install --python .venv/bin/python faster-whisper
Роли: если запись стерео (оператор и клиент на разных каналах) — роли точные.
Если моно — делим по эвристике (кто говорит первым — оператор); для точности нужна
диаризация (pyannote), её добавим, если дадут моно-записи.
"""
from __future__ import annotations

import os
import re
import subprocess
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

SR = 16000


@lru_cache(maxsize=2)
def _model(name: str | None = None):
    from faster_whisper import WhisperModel

    # на Mac CTranslate2 работает на CPU. large-v3-turbo: ~12 с на минуту аудио на M5; small в 2 раза быстрее,
    # но на шумных записях галлюцинирует (повторы фраз) — проверено на записи из зала 27.11
    # ASR_DEVICE=cuda на сервере с GPU (в десятки раз быстрее); на Mac — только cpu
    device = os.getenv("ASR_DEVICE", "cpu")
    compute = os.getenv("ASR_COMPUTE_TYPE", "float16" if device == "cuda" else "int8")
    return WhisperModel(name or os.getenv("ASR_MODEL", "large-v3-turbo"), device=device, compute_type=compute)


def load_audio(path: str, channel: int | None = None) -> np.ndarray:
    """Любой формат -> float32 моно 16 кГц через ffmpeg (обходим несовместимость faster-whisper с новым PyAV)."""
    af = ["-af", f"pan=mono|c0=c{channel}"] if channel is not None else ["-ac", "1"]
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, *af, "-ar", str(SR), "-f", "s16le", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def channels(path: str) -> int:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels",
                          "-of", "csv=p=0", path], check=True, capture_output=True, text=True).stdout.strip()
    m = re.search(r"\d+", out or "")  # ffprobe у части mp3 печатает «2,» (csv с хвостовым полем)
    return int(m.group(0)) if m else 1


class _Seg:
    __slots__ = ("start", "end", "text", "raw", "words", "unsure")

    def __init__(self, start: float, end: float, text: str, raw: str | None = None):
        self.start, self.end, self.text, self.raw = start, end, text, raw
        self.words: list[tuple[str, float, float, float | None]] = []  # (слово, начало, конец, уверенность Whisper)
        self.unsure: list[str] = []  # слова, которые два движка распознали по-разному и словарь не подтвердил


# Подсказка словарём предметной области: Whisper лучше пишет термины и названия
DOMAIN_PROMPT = ("Разговор оператора интернет-провайдера SkyNet с абонентом: тариф «Хочу СкайНэт», T-100, T-400, T-1000, "
                 "акция, абонемент, роутер Cudy, Wi-Fi, личный кабинет, заявка, подключение, мегабит.")


HOTWORDS = "СкайНэт Хочу СкайНэт T-100 T-400 T-500 T-1000 Кантри Cudy абонемент мегабит"
MIN_GAP_SEC = 1.5  # речь длиннее этого без текста считаем выпавшей и распознаём отдельно


def asr_backend() -> str:
    """whisper (по умолчанию: faster-whisper large-v3-turbo) | gigaam (GigaAM-v3 e2e RNNT через onnx-asr, MIT, эксперимент 28.11)."""
    return os.getenv("ASR_BACKEND", "whisper").lower()


GIGAAM_MAX_SEC = 20.0  # лимит длины фрагмента у GigaAM (~25 с), режем речевые участки VAD с запасом


@lru_cache(maxsize=1)
def _gigaam():
    import onnx_asr
    from huggingface_hub import snapshot_download

    # модель кладём в .cache/hf (как ECAPA — в .cache/models), не трогая общий кэш Hugging Face; CPU — как в Docker
    path = snapshot_download("istupakov/gigaam-v3-onnx", allow_patterns=["config.json", "v3_e2e_rnnt*"],
                             cache_dir=str(Path(os.getenv("HF_HOME") or Path(__file__).resolve().parent.parent / ".cache" / "hf") / "hub"))
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if os.getenv("ASR_DEVICE") == "cuda" else ["CPUExecutionProvider"]
    return onnx_asr.load_model("gigaam-v3-e2e-rnnt", path, providers=providers).with_timestamps()


def _gigaam_raw(audio: np.ndarray, vad: bool) -> list:
    """GigaAM -> сегменты в форме faster-whisper (start, end, text, words[start, end, word]), чтобы вся дальнейшая
    обработка (резка по паузам, полнота, нормализация, ECAPA, LLM-роли) была общей для обоих бэкендов.
    Подсказок домена (initial_prompt, hotwords) у GigaAM нет — термины чинит только нормализация."""
    from types import SimpleNamespace as NS

    regions = _speech_regions(audio) if vad else [(0.0, len(audio) / SR)]
    chunks = []
    for r0, r1 in regions:
        n = max(1, int(np.ceil((r1 - r0) / GIGAAM_MAX_SEC)))
        step = (r1 - r0) / n
        chunks += [(r0 + k * step, r0 + (k + 1) * step) for k in range(n)]
    out = []
    for c0, c1 in chunks:
        a0, a1 = max(0, int((c0 - 0.15) * SR)), min(len(audio), int((c1 + 0.15) * SR))
        if a1 - a0 < int(0.3 * SR):
            continue
        r = _gigaam().recognize(audio[a0:a1], sample_rate=SR)
        off = a0 / SR
        words: list = []
        new_word = True
        for tok, ts in zip(r.tokens, r.timestamps):
            t = float(ts) + off
            if tok.startswith(" "):
                new_word = True  # пробел в начале токена (или отдельный токен-пробел) — граница слова
            piece = tok.strip()
            if not piece:
                continue
            if new_word or not words:
                words.append(NS(start=t, end=t + 0.08, word=piece))
                new_word = False
            else:
                words[-1].word += piece
                words[-1].end = t + 0.08
        words = [w for w in words if w.word]
        merged: list = []
        for w in words:  # «2 300₽» -> «2300 рублей» (тысячи через пробел; Whisper пишет слитно)
            w.word = re.sub(r"(\d)₽", r"\1 рублей", w.word).replace("₽", "рублей")
            if merged and re.fullmatch(r"\d{1,2}", merged[-1].word) and re.match(r"\d{3}(?!\d)", w.word):
                merged[-1].word += w.word
                merged[-1].end = w.end
            else:
                merged.append(w)
        words = merged
        if words:
            out.append(NS(start=words[0].start, end=words[-1].end, text=" ".join(w.word for w in words), words=words))
    return out


def _vad_params() -> dict:
    """Детектор речи перед распознаванием. Запас до/после фразы и порог — из окружения, чтобы сравнить на эталоне.
    Тихое начало фразы (пожилой клиент, далеко от трубки) детектор по умолчанию отрезал: «по качеству» в ответе клиента
    пропало целиком (запись ментора, 28.11), с запасом Whisper его слышит."""
    return {"min_silence_duration_ms": 500, "speech_pad_ms": int(os.getenv("ASR_VAD_PAD_MS", "400")),
            "threshold": float(os.getenv("ASR_VAD_THRESHOLD", "0.5"))}


def _transcribe_raw(audio: np.ndarray, prompt: str | None, vad: bool):
    if asr_backend() == "gigaam":
        return _gigaam_raw(audio, vad)
    segs, _ = _model().transcribe(audio, language="ru", vad_filter=vad, beam_size=5, word_timestamps=True,
                                  vad_parameters=_vad_params() if vad else None, initial_prompt=prompt,
                                  hotwords=HOTWORDS, condition_on_previous_text=False)  # меньше «зацикливаний»
    return list(segs)


def _split(segs, gap: float, split_sentences: bool, offset: float = 0.0) -> list[_Seg]:
    out: list[_Seg] = []
    for s in segs:
        words = list(s.words or [])
        if not words:
            if s.text.strip():
                out.append(_Seg(s.start + offset, s.end + offset, s.text.strip()))
            continue
        w0 = words[0]
        cur = _Seg(w0.start + offset, w0.end + offset, w0.word.strip())
        cur.words.append((w0.word.strip(), w0.start + offset, w0.end + offset, getattr(w0, "probability", None)))
        for w in words[1:]:
            # для моно режем и по концу предложения: смена говорящего часто без заметной паузы
            if w.start + offset - cur.end > gap or (split_sentences and cur.text.rstrip()[-1:] in "?.!"):
                out.append(cur)
                cur = _Seg(w.start + offset, w.end + offset, w.word.strip())
            else:
                cur.text += " " + w.word.strip()
                cur.end = w.end + offset
            cur.words.append((w.word.strip(), w.start + offset, w.end + offset, getattr(w, "probability", None)))
        out.append(cur)
    return [x for x in out if x.text and not _is_hallucination(x.text)]


# ---------- проверка сомнительных слов вторым движком ----------


@lru_cache(maxsize=1)
def _morph():
    import pymorphy3

    return pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=1)
def _domain_words() -> frozenset:
    """Термины предметной области (из подсказки распознаванию и словаря нормализации) — словарём не проверяем."""
    words = re.findall(r"[а-яёa-z]{3,}", (DOMAIN_PROMPT + " " + HOTWORDS + " " + " ".join(r for _, r in _TERMS if isinstance(r, str)) + " роутер").lower())
    return frozenset(words)


# Отраслевая лексика провайдера (основы слов), которой нет в общем словаре: «акционных», «гигабитный», «абонентский»…
DOMAIN_STEMS = ("акцион", "абонент", "абонем", "гигабит", "мегабит", "провайд", "маршрутиз", "роутер", "раутер", "вайфа",
                "оптоволок", "оптик", "тариф", "безлимит", "переподключ", "кинотеатр", "приставк", "личн")


def _known(word: str) -> bool:
    w = re.sub(r"[^а-яё-]", "", word.lower()).strip("-")
    if any(w.startswith(st) for st in DOMAIN_STEMS):
        return True
    if w in _domain_words() or normalize_terms(word) != word:
        return True  # термин предметной области или известное искажение термина («скаймять») — его чинит нормализация
    if not w or re.search(r"[a-z0-9]", word.lower()):
        return True  # латиница, числа, термины — не проверяем словарём
    return all(_morph().word_is_known(p) for p in w.split("-") if p)


def _known_ru(word: str) -> bool:
    """Для слов, которые предлагает второй движок: русское словарное слово или термин (латинские обрывки «Iomi» — нет)."""
    w = re.sub(r"[^\w-]", "", word.lower())
    if re.search(r"[a-z]", w):
        return w in _domain_words()
    return _known(word)


def _is_name(word: str) -> bool:
    w = _tok(word)
    return bool(w) and any({"Name", "Surn", "Patr"} & set(str(p.tag).replace(",", " ").split()) for p in _morph().parse(w)[:2])


def _tok(w: str) -> str:
    return re.sub(r"[^\wё-]", "", w.lower())


VOTE_MAX_CONF = float(os.getenv("ASR_VOTE_MAX_CONF", "0.5"))


@lru_cache(maxsize=1)
def _tone():
    """Третий движок — T-one (Т-Банк, Apache 2.0, обучен на телефонии 8 кГц). Без пунктуации, числа словами."""
    import onnx_asr

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if os.getenv("ASR_DEVICE") == "cuda" else ["CPUExecutionProvider"]
    return onnx_asr.load_model("t-tech/t-one", providers=providers)


_NUM_WORDS = re.compile(r"^(?:ноль|од(?:ин|на|но)|дв[аеу]|тр[иёе]|четыр|пят|шест|сем|восем|девят|десят|двадцат|тридцат|сорок|"
                        r"пятьдесят|шестьдесят|семьдесят|восемьдесят|девяност|сто|двест|трист|четырест|пятьсот|шестьсот|семьсот|"
                        r"восемьсот|девятьсот|тысяч)", re.I)


def vote_words(audio: np.ndarray, segs: list, stats: dict | None = None) -> None:
    """Голосование трёх движков (как ROVER): если GigaAM и T-one на одном месте услышали одно и то же слово, а Whisper —
    другое, побеждают двое, даже если слово Whisper словарное («пестовая» / «Тестовая»). Числа не голосуют (T-one пишет
    словами), имена не меняем. Нет согласия двоих — остаётся Whisper."""
    import difflib

    fixed = 0
    for seg in segs:
        if not seg.words or seg.end - seg.start < 0.3:
            continue
        a0, a1 = max(0, int((seg.start - 0.3) * SR)), min(len(audio), int((seg.end + 0.3) * SR))
        try:
            g = _gigaam().recognize(audio[a0:a1], sample_rate=SR).text
            t = _tone().recognize(audio[a0:a1], sample_rate=SR)
        except Exception:  # noqa: BLE001 — движков нет — голосования нет
            return
        mine = [_tok(w) for w, *_ in seg.words]
        g_words = g.split()
        g_tok, t_tok = [_tok(w) for w in g_words], [_tok(w) for w in t.split()]
        agree = {}  # индекс слова Whisper -> слово, в котором сошлись GigaAM и T-one
        sm_g = difflib.SequenceMatcher(None, mine, g_tok)
        sm_t = difflib.SequenceMatcher(None, mine, t_tok)
        alt_t = {}
        for op, i1, i2, j1, j2 in sm_t.get_opcodes():
            if op == "replace" and i2 - i1 == j2 - j1:
                for k in range(i2 - i1):
                    alt_t[i1 + k] = t_tok[j1 + k]
        for op, i1, i2, j1, j2 in sm_g.get_opcodes():
            if op == "replace" and i2 - i1 == j2 - j1:
                for k in range(i2 - i1):
                    i, gw = i1 + k, g_tok[j1 + k]
                    if alt_t.get(i) == gw and gw != mine[i] and len(gw) >= 3:
                        agree[i] = g_words[j1 + k]
        new_words = [w for w, *_ in seg.words]
        for i, cand in agree.items():
            w = seg.words[i][0]
            if re.search(r"\d", w) or _NUM_WORDS.match(_tok(cand)) or _is_name(cand) or not _known_ru(cand):
                continue
            p = seg.words[i][3]
            if p is not None and p >= VOTE_MAX_CONF:
                continue  # Whisper уверен в своём слове — двое против одного не перевешивают (ложные «запишу»->«запишем»)
            name_like = i > 0 and w[:1].isupper() and not seg.words[i - 1][0].rstrip().endswith((".", "!", "?"))
            if name_like:
                continue
            punct = re.sub(r"^[\w-]+", "", new_words[i])
            new_words[i] = re.sub(r"[^\w-]+$", "", cand) + punct
            fixed += 1
        text = " ".join(new_words)
        if text != seg.text:
            seg.raw = seg.raw or seg.text
            seg.text = text
            seg.words = [(nw, *rest) for nw, (_, *rest) in zip(new_words, seg.words)]
    if stats is not None:
        stats["words_voted"] = fixed


def verify_words(audio: np.ndarray, segs: list, stats: dict | None = None) -> None:
    """Сомнительное слово = его нет в словаре русского языка и среди терминов предметной области. Такой фрагмент
    распознаёт второй движок (GigaAM-v3, другая архитектура — другие ошибки):
      - на том же месте словарное слово -> подставляем (исходное — в raw, видно в «исправленных терминах»);
      - то же слово (фамилия, редкое название) -> оставляем как есть;
      - другое несловарное -> не угадываем: помечаем «[неразборчиво]», модель разбора не строит на нём выводов.
    Общий механизм для акцента, плохой дикции и шума — без списков слов под конкретные звонки."""
    import difflib

    checked = replaced = unresolved = 0
    for seg in segs:
        # только несловарные слова и всегда (уверенность Whisper бывает высокой и у ошибки: «Несчатка» — 0,61);
        # словарные не трогаем: замена «например» -> «завтра» на записи ментора была ложной
        sus = [i for i, (w, _, _, p) in enumerate(seg.words) if len(_tok(w)) >= 3 and p is not None
               and not _known(w) and not re.search(r"\d", w)]
        if not sus:
            continue
        try:
            a0, a1 = max(0, int((seg.start - 0.3) * SR)), min(len(audio), int((seg.end + 0.3) * SR))
            alt = _gigaam().recognize(audio[a0:a1], sample_rate=SR).text
        except Exception:  # noqa: BLE001 — второго движка нет (не установлен onnx-asr) — только помечаем
            alt = ""
        mine = [_tok(w) for w, *_ in seg.words]
        theirs = alt.split()
        sm = difflib.SequenceMatcher(None, mine, [_tok(t) for t in theirs])
        new_words = [w for w, *_ in seg.words]
        for i in sus:
            checked += 1
            cand = None
            for op, i1, i2, j1, j2 in sm.get_opcodes():
                if i1 <= i < i2:
                    if op == "equal":
                        cand = "same"
                    elif op == "replace" and (i2 - i1) == (j2 - j1):
                        cand = theirs[j1 + (i - i1)]
                    elif op == "replace" and (i2 - i1) != (j2 - j1) and (i2 - i1) <= 3 and 1 <= (j2 - j1) <= 2:
                        # движки разбили по-разному: «Трож целиком» / «Ростелекомом» — меняем кусок целиком, если у второго
                        # движка только словарные слова без цифр, а у первого в куске нет цифр
                        span_new = theirs[j1:j2]
                        if (all(_known_ru(w) and not re.search(r"\d", w) and not _is_name(w) for w in span_new)
                                and not any(re.search(r"\d", w) for w, *_ in seg.words[i1:i2])
                                and all(new_words[k] is not None for k in range(i1, i2))):
                            punct = re.sub(r"^.*?([^\w-]*)$", r"\1", new_words[i2 - 1])
                            new_words[i1] = " ".join(re.sub(r"[^\w-]+$", "", w) for w in span_new) + punct
                            for k in range(i1 + 1, i2):
                                new_words[k] = None
                            replaced += 1
                        cand = "done"
                    break
            if cand in ("same", "done"):
                continue  # одно и то же у обоих движков (фамилия, название) или кусок уже заменён
            if cand is None or new_words[i] is None:
                continue  # второй движок не дал слова на этом месте — сверить не с чем, оставляем как есть
            name_like = (i > 0 and seg.words[i][0][:1].isupper() and not seg.words[i - 1][0].rstrip().endswith((".", "!", "?"))) \
                or _is_name(cand)
            if name_like:
                continue  # имена и фамилии («Кравцова»/«Кравцева») не меняем и не помечаем — правописание фамилии не наша задача
            if _known_ru(cand) and _tok(cand) != mine[i]:
                punct = re.sub(r"^[\w-]+", "", new_words[i])
                new_words[i] = re.sub(r"[^\w-]+$", "", cand) + punct
                replaced += 1
            else:
                seg.unsure.append(new_words[i])
                new_words[i] = new_words[i].rstrip(".,!?") + " [неразборчиво]" + re.sub(r"^[\w-]+", "", new_words[i])
                unresolved += 1
        text = " ".join(w for w in new_words if w is not None)
        if text != seg.text:
            seg.raw = seg.raw or seg.text
            seg.text = text
    if stats is not None:
        stats.update(words_checked=checked, words_fixed=replaced, words_unsure=unresolved)


def _speech_regions(audio: np.ndarray) -> list[tuple[float, float]]:
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    ts = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=500))
    return [(t["start"] / SR, t["end"] / SR) for t in ts]


def _uncovered(regions, segs: list[_Seg]) -> list[tuple[float, float]]:
    """Отрезки речи (по детектору речи), на которые не пришлось ни одного распознанного слова."""
    cov = sorted((x.start - 0.3, x.end + 0.3) for x in segs)
    gaps = []
    for r0, r1 in regions:
        t = r0
        for c0, c1 in cov:
            if c1 <= t or c0 >= r1:
                continue
            if c0 > t:
                gaps.append((t, c0))
            t = max(t, c1)
        if t < r1:
            gaps.append((t, r1))
    return [(g0, g1) for g0, g1 in gaps if g1 - g0 >= MIN_GAP_SEC]


def _segments(audio: np.ndarray, gap: float = 0.8, prompt: str | None = DOMAIN_PROMPT,
              split_sentences: bool = False, stats: dict | None = None) -> list[_Seg]:
    """Распознавание с проверкой полноты: Whisper иногда молча выкидывает отрезок (пойман на записи ментора 27.11 —
    пропало итоговое резюме). Речь без текста распознаём отдельно и вставляем; в stats — доля покрытой речи."""
    out = _split(_transcribe_raw(audio, prompt, vad=True), gap, split_sentences)
    regions = _speech_regions(audio)
    recovered, lost = [], []
    for g0, g1 in _uncovered(regions, out):
        a0, a1 = max(0, int((g0 - 0.3) * SR)), min(len(audio), int((g1 + 0.3) * SR))
        extra = _split(_transcribe_raw(audio[a0:a1], prompt, vad=False), gap, split_sentences, offset=a0 / SR)
        if extra:
            out += extra
            recovered.append((round(g0, 1), round(g1, 1)))
        else:
            lost.append((round(g0, 1), round(g1, 1)))
    out.sort(key=lambda x: x.start)
    if asr_backend() == "whisper" and os.getenv("ASR_VERIFY", "1") != "0":
        if os.getenv("ASR_VOTE", "0") == "1":  # голосование трёх движков: выключено — на эталоне давало ложные замены
            vote_words(audio, out, stats)
        verify_words(audio, out, stats)
    for x in out:  # термины SkyNet: исправляем известные искажения, исходный текст сохраняем
        fixed = normalize_terms(x.text)
        if fixed != x.text:
            x.raw, x.text = x.text, fixed
    if stats is not None:
        speech = sum(r1 - r0 for r0, r1 in regions) or 1.0
        missing = sum(g1 - g0 for g0, g1 in _uncovered(regions, out))
        stats.update(speech_sec=round(speech, 1), coverage=round(1 - missing / speech, 3), recovered=recovered,
                     lost=lost, normalized=sum(1 for x in out if getattr(x, "raw", None)))
    return out


# Белый список терминов SkyNet: только известные искажения распознавания, обычные слова не трогаем
_TERMS = [
    (re.compile(r"\b(?:бэк\s*сл[эыe]шь?|backslash)\s*", re.I), ""),  # служебный символ «\» из исходного текста; в живой речи не бывает
    (re.compile(r"\b[хh]очу\s+(?:скай|sky)\s*-?\s*\w*", re.I), "Хочу СкайНэт"),
    (re.compile(r"\bскай\s*-?\s*(?:нэт|нет|нед|нэд|мять|меть|мят|нить)\b|\bскаймять\b|\bскайнэт\b", re.I), "СкайНэт"),
    (re.compile(r"\bsky\s*net\b", re.I), "SkyNet"),  # GigaAM пишет «Skynet»
    (re.compile(r"\b(?:ти|тэ)\s*-?\s*(100|250|400|500|800|1000)\b", re.I), r"T-\1"),
    (re.compile(r"\b(?:qd|куди|кьюди|cudi)\b", re.I), "Cudy"),
    # оборудование из справочника skynet.ru и частые роутеры клиентов (демо 29.11: «qdwr 3000», «тендо ac 6», «раутер»)
    (re.compile(r"\b(?:qd|cudy)\s*-?\s*wr\s*-?\s*(\d{4})\b", re.I), r"Cudy WR\1"),
    (re.compile(r"\bwr\s+(3000|1300)\b", re.I), r"WR\1"),
    (re.compile(r"\b(?:тендо|тенда)\s*(?:ac|эй\s*си)\s*-?\s*(\d+)\b", re.I), r"Tenda AC\1"),
    (re.compile(r"\bl\s*tex\b|\bэлтекс\b", re.I), "Eltex"),
    (re.compile(r"\bкинетик\w*", re.I), "Keenetic"),
    (re.compile(r"\bраутер", re.I), lambda m: ("Р" if m.group(0)[0].isupper() else "р") + "оутер"),
    # провайдеры-конкуренты (клиенты называют, откуда уходят): «Рост целиком» — запись ментора, 28.11
    (re.compile(r"\bрост\s*(?:целиком|телеком|елеком)\b", re.I), "Ростелеком"),
    # числа: Whisper пишет «тысяча семьсот» как «1 -700», а тире между тарифом и ценой — как « -» (28.11, демо n01, s01)
    (re.compile(r"(?<![\d\w-])(\d) -(\d{3})(?!\d)"), r"\1\2"),
    (re.compile(r"(Хочу СкайНэт)\s*-\s*(\d)"), r"\1 \2"),
    (re.compile(r"(?<![\w-])[TТ]\s*-\s*(100|250|400|500|800|1000)\b"), r"T-\1"),
    (re.compile(r"(\d{2,}) -(\d{3,})(?!\d)"), r"\1 — \2"),
]


def normalize_terms(text: str) -> str:
    for pat, rep in _TERMS:
        text = pat.sub(rep, text)
    return text


# Whisper на тишине и шуме «дописывает» титры из обучающих данных (пойман на записи 27.11: «Субтитры сделал DimaTorzok»)
_HALLUCINATIONS = ("субтитры сделал", "субтитры создавал", "редактор субтитров", "продолжение следует",
                   "спасибо за просмотр", "подписывайтесь на канал")


def _is_hallucination(text: str) -> bool:
    t = text.lower()
    return any(h in t for h in _HALLUCINATIONS)


def transcribe(path: str, stereo_operator_channel: int | None = None) -> list[dict]:
    """Возвращает диалог в формате app.dialog: [{"role", "text", "start", "end"}]."""
    if stereo_operator_channel is not None:
        return _transcribe_stereo(path, stereo_operator_channel)
    turns, role, last_end = [], "operator", 0.0
    for s in _segments(load_audio(path)):
        if turns and s.start - last_end > 1.0:  # пауза > 1 с — грубая смена говорящего
            role = "client" if role == "operator" else "operator"
        if turns and turns[-1]["role"] == role:
            turns[-1]["text"] += " " + s.text.strip()
            turns[-1]["end"] = s.end
        else:
            turns.append({"role": role, "text": s.text.strip(), "start": s.start, "end": s.end})
        last_end = s.end
    return turns


def _transcribe_stereo(path: str, operator_channel: int) -> list[dict]:
    parts = []
    for ch, role in ((operator_channel, "operator"), (1 - operator_channel, "client")):
        parts += [{"role": role, "text": s.text.strip(), "start": s.start, "end": s.end}
                  for s in _segments(load_audio(path, ch))]
    parts.sort(key=lambda t: t["start"])
    merged: list[dict] = []
    for t in parts:
        if merged and merged[-1]["role"] == t["role"]:
            merged[-1]["text"] += " " + t["text"]
            merged[-1]["end"] = t["end"]
        else:
            merged.append(t)
    return merged


# ---------- роли: автоопределение стерео, LLM-разметка для моно ----------

ROLE_SYSTEM = """Это расшифровка звонка в отдел продаж интернет-провайдера SkyNet, разбитая на пронумерованные фрагменты.
Определи, кто говорит в каждом фрагменте: O — специалист SkyNet, C — клиент.

Специалист (O): приветствует от имени компании и представляется; задаёт вопросы про адрес, количество людей и устройств,
роутер; НАЗЫВАЕТ тарифы, скорости, цены, сроки акции, стоимость аренды или покупки оборудования; оформляет заявку,
называет номер заявки и время визита техника; прощается «всего доброго», «хорошего дня».
Клиент (C): рассказывает о себе и своей ситуации; СПРАШИВАЕТ про цены, акции, роутер, сроки; сомневается
(«дорого», «подумаю»); коротко соглашается («да», «хорошо», «ну давайте»).

Правила:
- Фрагмент, который ОТВЕЧАЕТ на вопрос предыдущего фрагмента, почти всегда принадлежит другому человеку.
- Конкретные цены, тарифы, «в аренду за …», «заявка оформлена», «номер …» — почти всегда специалист.
- Звонок начинает специалист.

Ответ — РОВНО одна строка на фрагмент: <номер> <O|C>. Без пояснений."""

_ROLE_LINE = re.compile(r"^\s*\[?(\d+)\]?\s*[:.)-]?\s*([OCОС])\b", re.I)


def stereo_is_real(path: str, threshold: float = 0.9) -> bool:
    """Диктофон пишет «стерео» с одинаковыми каналами. Реальное раздельное стерео — каналы слабо коррелированы."""
    if channels(path) < 2:
        return False
    l, r = load_audio(path, 0), load_audio(path, 1)
    n = min(len(l), len(r))
    if n == 0:
        return False
    l, r = l[:n:4], r[:n:4]
    if l.std() < 1e-4 or r.std() < 1e-4:
        return True  # один канал почти пустой — тоже раздельная запись
    return float(np.corrcoef(l, r)[0, 1]) < threshold


_OP_WORDS = ("skynet", "скайнет", "скайнэт", "меня зовут", "компания", "тариф", "мегабит", "мбит", "рубл", "акци",
             "заявк", "мастер", "подключ", "абонемент", "подскажите", "личном кабинете")


def operator_channel_from_text(channel_turns: list[dict], llm=None) -> tuple[int, str]:
    """Какой канал — специалист: голосование LLM по репликам; если LLM нет — по словам специалиста.
    «Кто заговорил первым» НЕ годится: на реальных записях первым говорит клиент («Алло»)."""
    score = {0: 0, 1: 0}
    for t in channel_turns:
        score[t["ch"]] += sum(w in t["text"].lower() for w in _OP_WORDS)
    kw = max(score, key=score.get) if score[0] != score[1] else None
    try:
        labels = label_roles_llm([_Seg(t["start"], t["end"], t["text"]) for t in channel_turns], llm)
    except Exception:  # noqa: BLE001 — нет LLM: остаются ключевые слова
        labels = None
    if labels:
        votes = {0: 0, 1: 0}
        for t, r in zip(channel_turns, labels):
            votes[t["ch"]] += 1 if r == "operator" else -1
        if votes[0] != votes[1]:
            return max(votes, key=votes.get), "llm" + ("" if kw is None or kw == max(votes, key=votes.get) else " (слова спорят)")
    if kw is not None:
        return kw, "keywords"
    return 0, "default"


def operator_channel(path: str) -> int:
    """Кто заговорил первым — оператор (входящий звонок: специалист отвечает приветствием)."""
    firsts = []
    for ch in (0, 1):
        segs = _segments(load_audio(path, ch))
        firsts.append(segs[0].start if segs else 1e9)
    return 0 if firsts[0] <= firsts[1] else 1


def label_roles_llm(segs: list, llm=None) -> list[str] | None:
    """-> ['operator'|'client', ...] на каждый микросегмент или None, если LLM не справилась."""
    from app.llm import LLM

    llm = llm or LLM()
    text = "\n".join(f"[{k}] {s.text}" for k, s in enumerate(segs, 1))
    raw = llm.chat([{"role": "system", "content": ROLE_SYSTEM}, {"role": "user", "content": text}],
                   max_tokens=12 * len(segs) + 50)
    got = {}
    for line in raw.splitlines():
        m = _ROLE_LINE.match(line.strip())
        if m:
            got[int(m.group(1))] = "operator" if m.group(2).upper() in ("O", "О") else "client"
    if len(got) < 0.6 * len(segs):
        return None
    roles, prev = [], "operator"
    for k in range(1, len(segs) + 1):
        prev = got.get(k, prev)  # пропуск -> тот же говорящий, что и раньше
        roles.append(prev)
    return roles


# ---------- диаризация по голосу (моно) ----------

@lru_cache(maxsize=1)
def _embedder():
    from speechbrain.inference.speaker import EncoderClassifier

    return EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                          savedir=str(Path(__file__).resolve().parent.parent / ".cache" / "models" / "ecapa"),
                                          run_opts={"device": "cpu"})


CENTROID_MIN_SEC = 1.5   # центры голосов — только по фрагментам с достаточной длиной (короткое «Хорошо,» — шум)
MIN_CLUSTER_SHARE = 0.08  # разбиение, где один «голос» — меньше 8% фрагментов (или < 3 фрагментов), — выброс, а не человек
# (15% было слишком строго: в демо-звонке n02 клиент говорит коротко, у него 13% длинных фрагментов)


def _kmeans2(X: np.ndarray, init: tuple[int, int], iters: int = 30) -> tuple[np.ndarray, np.ndarray]:
    c = np.stack([X[init[0]], X[init[1]]])
    assign = np.argmax(X @ c.T, axis=1)
    for _ in range(iters):
        assign = np.argmax(X @ c.T, axis=1)
        new = np.stack([X[assign == m].mean(0) if (assign == m).any() else c[m] for m in (0, 1)])
        new /= np.linalg.norm(new, axis=1, keepdims=True) + 1e-9
        if np.allclose(new, c):
            break
        c = new
    return c, assign


def voice_clusters(audio: np.ndarray, segs: list, min_len: float = 0.8) -> tuple[list[int | None], float]:
    """2 кластера голосов по ECAPA-эмбеддингам. -> (кластер 0/1 или None для коротких, разделимость; 0 — разбиение не удалось).

    Устойчивость к выбросам (пойман 28.11 на s01: одно «Хорошо,» стало отдельным «голосом», остальные 45 фрагментов —
    в другом кластере): центры по фрагментам ≥ CENTROID_MIN_SEC, несколько стартов, лучший — по сумме сходства с центром,
    кластер < MIN_CLUSTER_SHARE — неудача; фрагменты min_len…CENTROID_MIN_SEC относим к ближайшему центру.
    """
    import torch

    emb: dict[int, np.ndarray] = {}
    for k, s in enumerate(segs):
        if s.end - s.start < min_len:
            continue
        chunk = audio[int(s.start * SR): int(s.end * SR)]
        with torch.no_grad():
            e = _embedder().encode_batch(torch.from_numpy(chunk).unsqueeze(0)).squeeze().numpy()
        emb[k] = e / (np.linalg.norm(e) + 1e-9)
    labels: list[int | None] = [None] * len(segs)
    core = [k for k in emb if segs[k].end - segs[k].start >= CENTROID_MIN_SEC]
    if len(core) < 4:
        return labels, 0.0
    X = np.stack([emb[k] for k in core])
    sim = X @ X.T
    rng = np.random.default_rng(0)
    inits = [tuple(np.unravel_index(np.argmin(sim), sim.shape))]
    medoid = int(np.argmax(sim.sum(1)))  # самый «типичный» фрагмент и самый далёкий от него
    inits.append((medoid, int(np.argmin(sim[medoid]))))
    inits += [tuple(rng.choice(len(core), 2, replace=False)) for _ in range(8)]
    best = None
    for init in inits:
        c, assign = _kmeans2(X, init)
        share = min((assign == 0).mean(), (assign == 1).mean())
        if share < MIN_CLUSTER_SHARE or min((assign == 0).sum(), (assign == 1).sum()) < 3:
            continue
        cohesion = float(sum((X[assign == m] @ c[m]).sum() for m in (0, 1)))
        if best is None or cohesion > best[0]:
            best = (cohesion, c, assign)
    if best is None:
        return labels, 0.0  # нет разумного разбиения на двух людей -> роли по тексту (запасной режим, видно в интерфейсе)
    _, c, _ = best
    for k, e in emb.items():  # и центровые, и короткие (0,8–1,5 с) фрагменты — к ближайшему центру
        labels[k] = int(np.argmax(c @ e))
    return labels, float(1 - c[0] @ c[1])


def _merge(parts: list[dict]) -> list[dict]:
    merged: list[dict] = []
    for t in parts:
        if merged and merged[-1]["role"] == t["role"]:
            m = merged[-1]
            if "raw" in m or "raw" in t:  # исходный текст распознавания до исправления терминов
                m["raw"] = m.get("raw", m["text"]) + " " + t.get("raw", t["text"])
            m["text"] += " " + t["text"]
            m["end"] = t["end"]
            if t.get("unsure"):
                m["unsure"] = m.get("unsure", []) + t["unsure"]
        else:
            merged.append(dict(t))
    for k, t in enumerate(merged, 1):
        t["idx"] = k
        t["start"], t["end"] = round(t["start"], 2), round(t["end"], 2)
    return merged


def asr_pass(path: str, roles: str = "auto") -> dict:
    """Этап 1 (без LLM): распознавание, стерео-каналы или кластеры голосов. Результат — JSON-сериализуемый кэш."""
    t0 = time.time()
    method = roles
    if roles == "auto":
        method = "stereo" if stereo_is_real(path) else "voice"
    out: dict = {"duration": round(len(load_audio(path)) / SR, 1), "requested": method,
                 "model": "gigaam-v3-e2e-rnnt" if asr_backend() == "gigaam" else os.getenv("ASR_MODEL", "large-v3-turbo")}
    if method == "stereo":
        parts, cov = [], []
        for ch in (0, 1):
            st: dict = {}
            parts += [{"role": f"ch{ch}", "ch": ch, "text": x.text.strip(), "start": x.start, "end": x.end,
                       **({"raw": x.raw} if x.raw else {}), **({"unsure": x.unsure} if x.unsure else {})}
                      for x in _segments(load_audio(path, ch), stats=st)]
            cov.append(st)
        out.update(mode="stereo", channel_turns=_merge(sorted(parts, key=lambda t: t["start"])), completeness=_join_stats(cov))
    else:
        audio = load_audio(path)
        st: dict = {}
        segs = _segments(audio, gap=0.4, split_sentences=True, stats=st)
        out.update(mode="mono", segments=[{"text": x.text, "start": x.start, "end": x.end, **({"raw": x.raw} if x.raw else {}),
                                           **({"unsure": x.unsure} if x.unsure else {})}
                                          for x in segs], completeness=_join_stats([st]))
        if method == "voice":
            try:
                clusters, sep = voice_clusters(audio, segs)
                out.update(clusters=clusters, voice_separation=round(sep, 3))
            except Exception as e:  # noqa: BLE001 — нет модели/сети: останется LLM-разметка
                out["voice_error"] = str(e)[:200]
    out["asr_seconds"] = round(time.time() - t0, 1)
    return out


def _join_stats(parts: list[dict]) -> dict:
    speech = sum(p.get("speech_sec", 0) for p in parts) or 1.0
    covered = sum(p.get("speech_sec", 0) * p.get("coverage", 1) for p in parts)
    return {"coverage": round(covered / speech, 3), "speech_sec": round(speech, 1),
            "recovered": [r for p in parts for r in p.get("recovered", [])], "lost": [r for p in parts for r in p.get("lost", [])],
            "normalized": sum(p.get("normalized", 0) for p in parts),
            **{k: sum(p.get(k, 0) for p in parts) for k in ("words_checked", "words_fixed", "words_unsure", "words_voted")}}


def _renorm(t: dict) -> dict:
    """Повторная нормализация терминов на тексте из кэша; исходный текст распознавания остаётся в raw."""
    fixed = normalize_terms(t["text"])
    return t if fixed == t["text"] else {**t, "text": fixed, "raw": t.get("raw") or t["text"]}


_STREET = re.compile(r"(?:улиц[аеуы]?|проспект\w*|переул\w*|шоссе|по)\s+([А-Яа-яЁё]{4,}(?:ая|ой|ий|ый|ого|ему|ую|ова|ева|ина))\b"
                     r"|\b([А-Яа-яЁё]{4,}(?:ая|ой|ий|ый|ого|ова|ева|ина))\s*,?\s*(?:дом\s*)?(\d{1,3})\b"
                     r"|\b([А-Яа-яЁё]{4,}(?:ая|ой|ий|ый|ого|ова|ева|ина))\s+(?:улиц|проспект|переул|шоссе)", re.I)


def _streets(text: str) -> list[tuple[str, str | None]]:
    """(название улицы, номер дома или None) из реплики."""
    out = []
    for m in _STREET.finditer(text):
        if m.group(1):
            out.append((m.group(1), None))
        elif m.group(2):
            out.append((m.group(2), m.group(3)))
        else:
            out.append((m.group(4), None))
    return out


def reconcile_addresses(turns: list[dict]) -> list[dict]:
    """Сверка адреса внутри звонка: специалист повторяет адрес, и на его канале распознавание обычно точнее. Если название
    улицы у клиента отличается от названия у специалиста одной-двумя буквами (и совпадает номер дома, если он есть) —
    в реплике клиента подставляется вариант специалиста, исходный текст остаётся в raw («пестовая» -> «Тестовая»,
    запись ментора, 28.11). Только код, без модели: ничего не «додумывается» — берётся слово, прозвучавшее в звонке."""
    import difflib

    op_streets: dict[str, set] = {}
    for t in turns:
        if t["role"] == "operator":
            for name, house in _streets(t["text"]):
                op_streets.setdefault(name.lower(), set()).add(house)
    if not op_streets:
        return turns
    out = []
    for t in turns:
        text = t["text"]
        if t["role"] == "client":
            houses = set(re.findall(r"\b\d{1,3}\b", " ".join(x["text"] for x in turns if x["role"] == "client")))
            for name, _ in _streets(text):
                low = name.lower()
                if low in op_streets:
                    continue
                for cand, cand_houses in op_streets.items():
                    close = difflib.SequenceMatcher(None, low, cand).ratio() >= 0.8 and abs(len(low) - len(cand)) <= 1
                    same_house = not (cand_houses - {None}) or bool((cand_houses - {None}) & houses)
                    if close and same_house:
                        text = re.sub(rf"\b{re.escape(name)}\b", cand.capitalize(), text)
                        break
        out.append(t if text == t["text"] else {**t, "text": text, "raw": t.get("raw") or t["text"]})
    return out


def assign_roles(asr: dict, llm=None) -> tuple[list[dict], dict]:
    """Этап 2 (с LLM): роли для моно — голосование LLM по кластерам голосов; стерео — уже готово."""
    t0 = time.time()
    base = {"model": asr.get("model") or os.getenv("ASR_MODEL", "large-v3-turbo"), "duration": asr["duration"]}
    if asr["mode"] == "stereo":
        ct = asr["channel_turns"]
        op, how = operator_channel_from_text(ct, llm)
        ct = [_renorm(t) for t in ct]  # кэш мог быть записан до новых правил нормализации
        turns = _merge([{**{k: v for k, v in t.items() if k != "ch"}, "role": "operator" if t["ch"] == op else "client"} for t in ct])
        turns = reconcile_addresses(turns)
        return turns, {**base, "roles_method": "stereo", "operator_channel": op, "operator_channel_by": how,
                       "completeness": asr.get("completeness"), "seconds": round(asr["asr_seconds"] + time.time() - t0, 1)}
    segs = [_Seg(x["start"], x["end"], y["text"], y.get("raw")) for x in asr["segments"] for y in [_renorm(x)]]
    for seg, x in zip(segs, asr["segments"]):
        seg.unsure = list(x.get("unsure") or [])
    method = asr["requested"]
    llm_labels = label_roles_llm(segs, llm) if method in ("llm", "voice") and segs else None
    labels, meta = None, {"segments": len(segs)}
    clusters, sep = asr.get("clusters"), asr.get("voice_separation", 0.0)
    if method == "voice" and clusters and sep >= 0.25 and any(c is not None for c in clusters):
        meta["voice_separation"] = sep
        # какой кластер — специалист: голосование LLM-меток, иначе — кто заговорил первым (входящий звонок)
        votes = {0: 0, 1: 0}
        for c, r in zip(clusters, llm_labels or []):
            if c is not None:
                votes[c] += 1 if r == "operator" else -1
        first = next(c for c in clusters if c is not None)
        op = max(votes, key=votes.get) if llm_labels and votes[0] != votes[1] else first
        labels = []
        for k, c in enumerate(clusters):
            if c is not None:
                labels.append("operator" if c == op else "client")
            else:  # короткий фрагмент («да», «хорошо») — метка LLM или соседа
                labels.append(llm_labels[k] if llm_labels else (labels[-1] if labels else "operator"))
        method = "voice"
    elif "voice_error" in asr:
        meta["voice_error"] = asr["voice_error"]
    if labels is None and llm_labels is not None:
        labels, method = llm_labels, "llm"
    if labels is None:
        method, labels, role, last = "pauses", [], "operator", 0.0
        for s_ in segs:
            if labels and s_.start - last > 1.0:
                role = "client" if role == "operator" else "operator"
            labels.append(role)
            last = s_.end
    turns = _merge([{"role": r, "text": s_.text, "start": s_.start, "end": s_.end, **({"raw": s_.raw} if s_.raw else {}),
                     **({"unsure": s_.unsure} if s_.unsure else {})}
                    for s_, r in zip(segs, labels)])
    turns = reconcile_addresses(turns)
    return turns, {**base, "roles_method": method, "completeness": asr.get("completeness"),
                   "seconds": round(asr["asr_seconds"] + time.time() - t0, 1), **meta}


def release_models() -> None:
    """Освободить память Whisper и ECAPA перед этапом LLM (16 ГБ RAM)."""
    import gc

    _model.cache_clear()
    _embedder.cache_clear()
    gc.collect()


def transcribe_call(path: str, roles: str = "auto", llm=None) -> tuple[list[dict], dict]:
    """Звонок -> (реплики с idx/start/end, мета). roles: auto | stereo | voice (голос + LLM) | llm | pauses."""
    return assign_roles(asr_pass(path, roles), llm)


def talk_metrics(turns: list[dict]) -> dict:
    """Метрики, доступные только для звонков: доля речи, паузы, длительность."""
    if not turns or "start" not in turns[0]:
        return {}
    dur = {"operator": 0.0, "client": 0.0}
    long_pauses = 0
    for prev, cur in zip(turns, turns[1:]):
        if cur["start"] - prev["end"] > 5:
            long_pauses += 1
    for t in turns:
        dur[t["role"]] += t["end"] - t["start"]
    total = sum(dur.values()) or 1
    return {
        "duration_sec": round(turns[-1]["end"] - turns[0]["start"], 1),
        "operator_talk_share": round(dur["operator"] / total, 2),
        "long_pauses_5s": long_pauses,
    }
