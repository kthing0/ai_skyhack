"""Расшифровка аудиофайла в текст с таймкодами (для записей без разделения ролей: встречи, диктофон).
python -m scripts.transcribe <аудио> [выход.md] [--prompt "словарь терминов"]
Для звонков оператор/клиент используйте app.asr.transcribe (роли по каналам или паузам).
"""
import argparse
import time
from pathlib import Path

from app.asr import _segments, load_audio


def fmt(t: float) -> str:
    return f"{int(t // 60):02d}:{int(t % 60):02d}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--para-gap", type=float, default=2.0, help="пауза (с), после которой начинается новый абзац")
    a = ap.parse_args()
    out = Path(a.out or Path(a.audio).with_suffix(".md"))
    t0 = time.time()
    audio = load_audio(a.audio)
    segs = _segments(audio, prompt=a.prompt) if a.prompt else _segments(audio)
    paras, cur, last = [], None, -1e9
    for s in segs:
        if cur is None or s.start - last > a.para_gap:
            cur = [s.start, s.text]
            paras.append(cur)
        else:
            cur[1] += " " + s.text
        last = s.end
    dur = len(audio) / 16000
    body = "\n\n".join(f"**[{fmt(st)}]** {txt}" for st, txt in paras)
    out.write_text(f"# Расшифровка: {Path(a.audio).name}\n\n> Автоматически (faster-whisper large-v3-turbo, локально), "
                   f"{fmt(dur)} аудио за {time.time() - t0:.0f} с. Возможны ошибки распознавания.\n\n{body}\n", encoding="utf-8")
    print(f"{out}: {len(paras)} абзацев, {fmt(dur)} аудио за {time.time() - t0:.0f} с")


if __name__ == "__main__":
    main()
