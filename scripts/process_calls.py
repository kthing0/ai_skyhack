"""Офлайн-конвейер: calls/<сотрудник>/*.(mp3|wav|m4a|txt|json) -> data/calls/<сотрудник>/<звонок>.json

Шаги: ASR (faster-whisper) -> роли (стерео / голос + LLM / паузы) -> разбор по чек-листу продаж ->
детектор «вопрос → ответ» -> выжимка и коучинг -> светофор и оценка. Интерфейс только читает результат.

python -m scripts.process_calls [--src calls] [--employee ivanov] [--skip-existing] [--no-coaching] [--limit N] [--stage all|asr|qa]
Этапы разделены по памяти (16 ГБ RAM): asr — модель Ollama выгружается, работают Whisper + ECAPA, результат кэшируется
в data/asr_cache/; qa — модели распознавания освобождаются, работает LLM (роли по голосам + разбор). all = asr, затем qa.
Текстовые звонки (.txt «Оператор: … / Клиент: …» или .json со списком реплик) идут без ASR — удобно для демо.
Решения руководителя по замечаниям при пересчёте сохраняются, если звонок не менялся (--keep-decisions по умолчанию).
"""
from __future__ import annotations

import argparse
import os
import json
import logging
import shutil
import sys
import time
from pathlib import Path

from app import storage
from app.dialog import parse_dialog
from app.review import load_checklist, review

AUDIO = {".mp3", ".wav", ".m4a", ".ogg", ".flac"}
TEXT = {".txt", ".json"}
ROOT = Path(__file__).resolve().parent.parent


def load_turns(path: Path) -> tuple[list[dict], dict]:
    if path.suffix in AUDIO:
        from app.asr import transcribe_call

        return transcribe_call(str(path))
    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw) if path.suffix == ".json" else raw
    if isinstance(data, dict):  # {"turns": [...]} — готовые реплики с таймкодами
        data = data.get("turns") or data.get("dialog")
    turns = parse_dialog(data)
    for k, t in enumerate(turns, 1):
        t["idx"] = k
    return turns, {"model": None, "roles_method": "text", "duration": None}


def asr_cache_path(employee: str, path: Path) -> Path:
    sub = "asr_cache" if os.getenv("ASR_BACKEND", "whisper") == "whisper" else f"asr_cache_{os.getenv('ASR_BACKEND')}"
    return storage.DATA_DIR / sub / employee / f"{path.stem}.json"


def process_one(path: Path, employee: str, checklist: dict, checklist_name: str, coaching: bool) -> dict:
    t0 = time.time()
    cache = asr_cache_path(employee, path)
    if path.suffix in AUDIO and cache.exists():
        from app.asr import assign_roles

        turns, asr = assign_roles(json.loads(cache.read_text(encoding="utf-8")))
    else:
        turns, asr = load_turns(path)
    for k, t in enumerate(turns, 1):
        t["idx"] = k
    r = review(turns, checklist, with_coaching=coaching)
    audio_rel = None
    if path.suffix in AUDIO:  # копию аудио кладём рядом с данными — UI не зависит от исходной папки
        dst = storage.calls_dir() / employee / path.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.resolve() != path.resolve():
            shutil.copy2(path, dst)
        audio_rel = str(dst.relative_to(storage.DATA_DIR))
    call = {
        "id": f"{employee}/{path.stem}", "employee": employee, "audio": audio_rel, "source_file": str(path),
        "duration": asr.get("duration") or (turns[-1].get("end") if turns and "end" in turns[-1] else None),
        "asr": asr, "checklist": checklist_name, "summary": r["summary"], "turns": turns, "na": r["na"],
        "flags": r["flags"], "findings": r["findings"], "coaching": r["coaching"], "pairs": r["pairs"], "checks": r.get("checks", {}),
        "diag": {**r["diag"], "total_seconds": round(time.time() - t0, 1), "llm": r.get("llm")}, "processed_at": storage.now(),
    }
    return storage.compute_call_state(call, checklist)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "calls"))
    ap.add_argument("--employee", default=None)
    ap.add_argument("--checklist", default=str(ROOT / "checklists" / "sales.yaml"))
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--no-coaching", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stage", default="all", choices=["all", "asr", "qa"])
    ap.add_argument("--workers", type=int, default=1, help="параллельный разбор (этап qa)")
    ap.add_argument("--asr", default=os.getenv("ASR_BACKEND", "whisper"), choices=["whisper", "gigaam"],
                    help="распознавание: whisper (по умолчанию) или gigaam (GigaAM-v3, эксперимент)")
    a = ap.parse_args()
    os.environ["ASR_BACKEND"] = a.asr
    logging.basicConfig(level=logging.WARNING)

    checklist = load_checklist(a.checklist)
    name = Path(a.checklist).stem
    src = Path(a.src)
    dirs = [src / a.employee] if a.employee else sorted(p for p in src.iterdir() if p.is_dir())
    files = [(d.name, f) for d in dirs for f in sorted(d.iterdir())
             if f.suffix in AUDIO | TEXT and not f.name.endswith(".ref.json")]
    if a.limit:
        files = files[: a.limit]
    print(f"{len(files)} звонков в {src}", file=sys.stderr)
    todo = [(emp, f) for emp, f in files if not (a.skip_existing and storage.call_path(f"{emp}/{f.stem}").exists())]
    if a.stage in ("all", "asr"):
        audio = [(emp, f) for emp, f in todo if f.suffix in AUDIO and not asr_cache_path(emp, f).exists()]
        if audio:
            import subprocess

            from app.asr import asr_pass, release_models

            try:  # освободить RAM, если LLM — локальная Ollama на этой же машине
                subprocess.run(["ollama", "stop", os.getenv("LLM_MODEL", "qwen3.5:9b")], capture_output=True, timeout=30)
            except (FileNotFoundError, subprocess.TimeoutExpired):
                pass  # в контейнере ollama нет: LLM на хосте или отдельном сервере (пойман smoke-тестом Docker 28.11)
            for k, (emp, f) in enumerate(audio, 1):
                t0 = time.time()
                try:
                    res = asr_pass(str(f))
                except Exception as e:  # noqa: BLE001
                    print(f"[asr {k}/{len(audio)}] {emp}/{f.stem}: ОШИБКА {e}", file=sys.stderr)
                    continue
                cp = asr_cache_path(emp, f)
                cp.parent.mkdir(parents=True, exist_ok=True)
                cp.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
                print(f"[asr {k}/{len(audio)}] {emp}/{f.stem}: {res['mode']} {res['duration']:.0f} с аудио за {time.time() - t0:.0f} с"
                      + (f", голоса различимы на {res['voice_separation']}" if "voice_separation" in res else ""), file=sys.stderr)
            release_models()
    if a.stage == "asr":
        return
    done = 0

    def one(item):
        k, (emp, f) = item
        cid = f"{emp}/{f.stem}"
        try:
            call = process_one(f, emp, checklist, name, not a.no_coaching)
        except Exception as e:  # noqa: BLE001 — один плохой файл не должен ронять пакет
            print(f"[{k}/{len(todo)}] {cid}: ОШИБКА {e}", file=sys.stderr, flush=True)
            return 0
        storage.save_call(call)
        crit = sum(f_["severity"] == "critical" for f_ in call["findings"])
        cov = (call["asr"].get("completeness") or {}).get("coverage")
        print(f"[{k}/{len(todo)}] {cid}: {call['color']:<6} оценка {call['score']:>4}  замечаний {len(call['findings'])} "
              f"(критичных {crit})  роли={call['asr']['roles_method']}" + (f"  полнота {cov:.0%}" if cov is not None else "")
              + f"  {call['diag']['total_seconds']} с", file=sys.stderr, flush=True)
        return 1

    from concurrent.futures import ThreadPoolExecutor

    # --workers > 1 имеет смысл на сервере, где LLM обслуживает несколько запросов параллельно (OLLAMA_NUM_PARALLEL / vLLM)
    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        done = sum(ex.map(one, list(enumerate(todo, 1))))
    print(f"готово: {done}", file=sys.stderr)


if __name__ == "__main__":
    main()
