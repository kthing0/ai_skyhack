"""Прогон агента на размеченном наборе и подсчёт метрик для слайда «Результаты».

Сравнивает режимы rules / simple / evidence на одних и тех же диалогах.
По пункту: accuracy, precision/recall/F1 обнаружения (нарушения для check, сигнала для flag), каппа Коэна.
Итог: macro-F1 и MAE оценки 0-10 с 95% бутстреп-интервалами, доля диалогов без единой ошибки,
p50/p95 секунд на диалог, средняя длина ответа модели, доля пропущенных пунктов и невалидных ссылок.

Запуск:  python -m eval.run_eval --data eval/data/benchmark_50.jsonl --modes rules,simple,evidence --concurrency 2
Другая модель:  LLM_MODEL=qwen3:8b python -m eval.run_eval ...
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from app.llm import LLM
from app.qa import compute_score, evaluate, load_checklist

REPORTS = Path("eval/reports")


def binary_metrics(truth: list[bool], pred: list[bool]) -> dict:
    tp = sum(t and p for t, p in zip(truth, pred))
    fp = sum(not t and p for t, p in zip(truth, pred))
    fn = sum(t and not p for t, p in zip(truth, pred))
    tn = sum(not t and not p for t, p in zip(truth, pred))
    n = len(truth) or 1
    precision = tp / (tp + fp) if tp + fp else (1.0 if not fn else 0.0)
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    return dict(accuracy=po, precision=precision, recall=recall, f1=f1, kappa=kappa, support=tp + fn, n=len(truth))


def _positive(item: dict, v: bool | None) -> bool:
    """Положительный класс: нарушение у check, наличие сигнала у flag. None (пропуск) = не обнаружено."""
    if v is None:
        return False
    return bool(v) if item.get("kind", "check") == "flag" else not v


def item_metrics(pairs: list[tuple[dict, dict]], checklist: dict) -> dict:
    out = {}
    for item in checklist["items"]:
        truth = [_positive(item, r["labels"][item["id"]]) for r, _ in pairs]
        pred = [_positive(item, p.get(item["id"])) for _, p in pairs]
        out[item["id"]] = {"title": item["title"], "kind": item.get("kind", "check"), **binary_metrics(truth, pred)}
    return out


def macro_f1_and_mae(pairs, checklist) -> tuple[float, float]:
    m = item_metrics(pairs, checklist)
    f1 = sum(x["f1"] for x in m.values()) / len(m)
    mae = sum(abs(compute_score(p, checklist) - r["score"]) for r, p in pairs) / (len(pairs) or 1)
    return f1, mae


def bootstrap_ci(pairs, checklist, iters: int = 1000, seed: int = 0) -> dict:
    rng = random.Random(seed)
    f1s, maes = [], []
    for _ in range(iters):
        sample = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        f1, mae = macro_f1_and_mae(sample, checklist)
        f1s.append(f1)
        maes.append(mae)
    f1s.sort()
    maes.sort()
    lo, hi = int(0.025 * iters), int(0.975 * iters) - 1
    return {"macro_f1_ci": [f1s[lo], f1s[hi]], "score_mae_ci": [maes[lo], maes[hi]]}


def _pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def run_mode(rows: list[dict], checklist: dict, mode: str, llm: LLM | None, concurrency: int) -> dict:
    def one(row):
        try:
            return evaluate(row["dialog"], checklist, mode=mode, llm=llm)
        except Exception as e:  # noqa: BLE001 — сбой одного диалога не должен ронять прогон
            print(f"  [{mode}] {row['id']}: ошибка {e}", file=sys.stderr)
            return None

    t0, results, done = time.time(), [None] * len(rows), 0
    workers = 1 if mode == "rules" else concurrency
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, r): k for k, r in enumerate(rows)}
        for f in futs:
            results[futs[f]] = f.result()
            done += 1
            if mode != "rules":
                print(f"  [{mode}] {done}/{len(rows)}  {time.time() - t0:.0f}s", file=sys.stderr, end="\r")
    wall = time.time() - t0

    pairs = [(r, res.values()) for r, res in zip(rows, results) if res is not None]
    ok_res = [res for res in results if res is not None]
    per_item = item_metrics(pairs, checklist)
    f1, mae = macro_f1_and_mae(pairs, checklist)
    n_items = len(checklist["items"])
    secs = [res.seconds for res in ok_res]
    errors_detail = []
    for r, res in zip(rows, results):
        if res is None:
            continue
        wrong = {k: {"truth": v, "pred": res.values().get(k)} for k, v in r["labels"].items() if res.values().get(k) != v}
        if wrong:
            errors_detail.append({"id": r["id"], "traps": r.get("traps", []), "wrong": wrong})
    return {
        "mode": mode,
        "n": len(rows),
        "errors": len(rows) - len(ok_res),
        "macro_f1": f1,
        "score_mae": mae,
        **(bootstrap_ci(pairs, checklist) if pairs else {}),
        "exact_match": sum(all(p.get(k) == v for k, v in r["labels"].items()) for r, p in pairs) / (len(pairs) or 1),
        "p50_sec": _pct(secs, 0.5),
        "p95_sec": _pct(secs, 0.95),
        "throughput_dialogs_per_min": 60 * len(rows) / wall if wall else 0,
        "avg_output_tokens": statistics.mean(res.diag.get("completion_tokens", 0) for res in ok_res) if ok_res else 0,
        "missing_rate": sum(len(res.diag.get("missing_items", [])) for res in ok_res) / ((len(ok_res) or 1) * n_items),
        "invalid_turn_ref_rate": sum(res.diag.get("invalid_turn_refs", 0) for res in ok_res) / ((len(ok_res) or 1) * n_items),
        "role_mismatch_rate": sum(res.diag.get("role_mismatch", 0) for res in ok_res) / ((len(ok_res) or 1) * n_items),
        "trap_accuracy": _trap_accuracy(rows, results),
        "per_item": per_item,
        "errors_detail": errors_detail,
    }


def _trap_accuracy(rows, results) -> float | None:
    """Доля диалогов-ловушек, где все пункты определены верно."""
    tr = [(r, res) for r, res in zip(rows, results) if r.get("traps") and res is not None]
    if not tr:
        return None
    return sum(all(res.values().get(k) == v for k, v in r["labels"].items()) for r, res in tr) / len(tr)


def to_markdown(results: list[dict], llm_label: str, data: str) -> str:
    lines = [f"## Сводка (модель: {llm_label}, данные: {data}, диалогов: {results[0]['n']})", "",
             "| Режим | Macro-F1 [95% CI] | MAE оценки [95% CI] | Все пункты верно | Ловушки верно | p50 / p95 сек | Диал./мин | Ток. ответа | Пропуски | Неверн. ссылки | Сбои |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        ci_f1 = r.get("macro_f1_ci", [0, 0])
        ci_mae = r.get("score_mae_ci", [0, 0])
        trap = "—" if r["trap_accuracy"] is None else f"{r['trap_accuracy']:.0%}"
        lines.append(
            f"| {r['mode']} | {r['macro_f1']:.2f} [{ci_f1[0]:.2f}–{ci_f1[1]:.2f}] | {r['score_mae']:.2f} [{ci_mae[0]:.2f}–{ci_mae[1]:.2f}] "
            f"| {r['exact_match']:.0%} | {trap} | {r['p50_sec']:.1f} / {r['p95_sec']:.1f} | {r['throughput_dialogs_per_min']:.1f} "
            f"| {r['avg_output_tokens']:.0f} | {r['missing_rate']:.1%} | {r['invalid_turn_ref_rate']:.1%} | {r['errors']} |")
    lines += ["", "## По пунктам: F1 / recall / precision (положительный класс — нарушение или сигнал)", "",
              "| Пункт | " + " | ".join(r["mode"] for r in results) + " |",
              "|---|" + "---|" * len(results)]
    for iid, m in results[0]["per_item"].items():
        cells = [f"{r['per_item'][iid]['f1']:.2f} / {r['per_item'][iid]['recall']:.2f} / {r['per_item'][iid]['precision']:.2f}"
                 for r in results]
        lines.append(f"| {m['title']} (n+={m['support']}) | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="eval/data/benchmark_50.jsonl")
    ap.add_argument("--modes", default="rules,simple,evidence")
    ap.add_argument("--checklist", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    checklist = load_checklist(args.checklist) if args.checklist else load_checklist()
    rows = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    llm = LLM()
    results = []
    for mode in args.modes.split(","):
        print(f"== {mode}", file=sys.stderr)
        results.append(run_mode(rows, checklist, mode.strip(), llm, args.concurrency))
        print(file=sys.stderr)

    md = to_markdown(results, llm.label, args.data)
    print(md)
    REPORTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S") + (f"-{args.tag}" if args.tag else "")
    (REPORTS / f"{stamp}.json").write_text(
        json.dumps({"model": llm.label, "data": args.data, "concurrency": args.concurrency, "results": results},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    (REPORTS / f"{stamp}.md").write_text(md, encoding="utf-8")
    print(f"\nОтчёт: {REPORTS}/{stamp}.md", file=sys.stderr)


if __name__ == "__main__":
    main()
