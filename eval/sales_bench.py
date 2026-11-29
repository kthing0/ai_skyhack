"""Бенчмарк продаж: сборка из eval/data/sales_benchmark_src/*.txt и оценка режимов rules / simple / hybrid.

Формат блока (пишет человек/субагент вручную):
### s01 | сценарий | fail: price_after_promo, question_answered | na: objections | flag: no_order | pairs: 8>13 money; 10>- terms | trap: late_answer_pdf
Оператор: …
Клиент: …

python -m eval.sales_bench build
python -m eval.sales_bench eval [--split test] [--modes rules,simple,hybrid] [--concurrency 2] [--limit N] [--tag x]
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from app.dialog import format_dialog, parse_dialog, speaker_text
from app.llm import LLM
from app.qa import _rule_value
from app.review import LATE_TURNS, apply_fact_rules, assess, detect_pairs, extract_facts, load_checklist, pair_severity
from eval.run_eval import binary_metrics

SRC = Path("eval/data/sales_benchmark_src")
OUT = Path("eval/data/sales_benchmark.jsonl")
REPORTS = Path("eval/reports")
DEV_N = 12  # s01–s12 — dev (по ним можно смотреть ошибки), остальные — test


# ---------- сборка ----------

def _parse_pairs(val: str) -> list[dict]:
    out = []
    for part in [p.strip() for p in val.split(";") if p.strip() and p.strip() != "-"]:
        m = re.match(r"^(\d+)\s*>\s*(\d+|-)\s+(money|terms|other)$", part)
        if not m:
            raise ValueError(f"не разобрана пара: {part!r}")
        out.append({"q": int(m.group(1)), "a": int(m.group(2)) if m.group(2).isdigit() else None, "topic": m.group(3)})
    return out


def build() -> list[dict]:
    cl = load_checklist()
    checks = [i["id"] for i in cl["items"] if i.get("kind", "check") == "check"]
    rows = []
    for f in sorted(SRC.glob("*.txt")):
        for block in [b for b in f.read_text(encoding="utf-8").split("\n### ") if b.strip()]:
            head, _, body = block.lstrip("#").strip().partition("\n")
            parts = [p.strip() for p in head.split("|")]
            meta = {"id": parts[0], "scenario": parts[1]}
            rest = "|".join(parts[2:])
            fields = {}
            for key in ("fail", "na", "flag", "pairs", "trap"):
                m = re.search(rf"{key}:\s*(.*?)(?=\|\s*(fail|na|flag|pairs|trap):|$)", rest)
                fields[key] = m.group(1).strip() if m else "-"
            lst = lambda v: [x.strip() for x in v.split(",") if x.strip() and x.strip() != "-"]
            fail, na, flags = set(lst(fields["fail"])), set(lst(fields["na"])), set(lst(fields["flag"]))
            labels = {c: ("na" if c in na else c not in fail) for c in checks}
            labels["question_answered"] = "question_answered" not in fail
            labels["no_order"] = "no_order" in flags
            turns = parse_dialog(body)
            rows.append({**meta, "dialog": turns, "labels": labels, "pairs": _parse_pairs(fields["pairs"]),
                         "traps": lst(fields["trap"]), "split": "dev" if int(meta["id"][1:]) <= DEV_N else "test",
                         "source": "handwritten:claude-subagent"})
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return rows


# ---------- предсказания ----------

def score_from_labels(labels: dict, cl: dict) -> float:
    items = [i for i in cl["items"] if i.get("kind", "check") in ("check", "pair") and labels.get(i["id"]) != "na"]
    w = lambda i: i.get("weight", {"critical": 2, "minor": 1}.get(i.get("severity", "minor"), 1))
    total = sum(w(i) for i in items)
    bad = [i for i in items if labels.get(i["id"]) is False]
    score = 10 * (total - sum(w(i) for i in bad)) / total if total else 10.0
    return round(min(score, 3.0) if any(i.get("severity") == "critical" for i in bad) else score, 1)


def color_from_labels(labels: dict, cl: dict, minor: set | frozenset = frozenset()) -> str:
    """Светофор как в интерфейсе: нарушение критичного пункта — red, только некритичного — yellow, нет нарушений — green.
    (Пара «вопрос → ответ» считается критичной; в интерфейсе её критичность зависит от темы и задержки.)"""
    bad = [i for i in cl["items"] if i.get("kind", "check") in ("check", "pair") and labels.get(i["id"]) is False]
    if any(i.get("severity") == "critical" and i["id"] not in minor for i in bad):
        return "red"
    return "yellow" if bad else "green"


def traffic_metrics(gold: list[dict], pred: list[dict], cl: dict, minor: list[set] | None = None) -> dict:
    """minor[k] — пункты, нарушение которых в предсказании некритичное (непроверенное кодом «сверить цену») — как в интерфейсе."""
    g = [color_from_labels(x, cl) for x in gold]
    p = [color_from_labels(x, cl, (minor or [frozenset()] * len(pred))[k]) for k, x in enumerate(pred)]
    out = {"color_accuracy": statistics.mean(a == b for a, b in zip(g, p)),
           "needs_review": binary_metrics([c != "green" for c in g], [c != "green" for c in p]),
           "red": binary_metrics([c == "red" for c in g], [c == "red" for c in p]),
           "gold_colors": {c: g.count(c) for c in ("red", "yellow", "green")},
           "pred_colors": {c: p.count(c) for c in ("red", "yellow", "green")}}
    return out


def gold_problem_pairs(row: dict) -> set[int]:
    return {p["q"] for p in row["pairs"] if p["a"] is None or p["a"] - p["q"] >= LATE_TURNS}


def predict(row: dict, mode: str, cl: dict, llm: LLM) -> dict:
    turns = row["dialog"]
    meta: dict = {}
    acc_verified = None
    t0 = time.time()
    if mode == "rules":
        vals = {i["id"]: _rule_value(i, turns) if i.get("rule") else (i.get("kind") != "flag")
                for i in cl["items"] if i.get("kind", "check") in ("check", "flag")}
        # вопрос клиента = реплика с «?», ответ — следующая реплика специалиста (всегда «вовремя»)
        pairs = []
        for k, t in enumerate(turns, 1):
            if t["role"] == "client" and "?" in t["text"]:
                a = next((j for j in range(k + 1, len(turns) + 1) if turns[j - 1]["role"] == "operator"), None)
                pairs.append({"q": k, "a": a, "topic": "other"})
    elif mode == "simple":
        ids = [i["id"] for i in cl["items"] if i.get("kind", "check") in ("check", "flag", "pair")]
        items = "\n".join(f"- {i['id']}: {i['title']}" for i in cl["items"] if i["id"] in ids)
        data = llm.chat_json(f"Оцени звонок специалиста отдела продаж по чек-листу (true — выполнено / присутствует).\n\n"
                             f"Чек-лист:\n{items}\n\nВерни ТОЛЬКО JSON: {{{', '.join(f'\"{x}\": true/false' for x in ids)}}}\n\n"
                             f"Диалог:\n{format_dialog(turns)}",
                             system="Ты эксперт по качеству продаж. Отвечаешь строго в формате JSON.", meta=meta)
        vals = {k: (bool(data.get(k)) if data.get(k) is not None else None) for k in ids}
        pairs = None
        vals["question_answered"] = vals.get("question_answered")
    else:  # hybrid / evidence (evidence — без правила фактов, для сравнения)
        res, diag = assess(turns, cl, llm, None, meta)
        pairs = detect_pairs(turns, llm, meta)
        if mode == "hybrid":
            apply_fact_rules(res, extract_facts(turns, llm, meta), pairs, turns)
            if "accurate_info" in res:
                from app.price_check import decide_accurate_info, extract_prices
                res["accurate_info"] = decide_accurate_info(res["accurate_info"], extract_prices(turns, llm, meta), turns)
                acc_verified = bool(res["accurate_info"].get("verified"))
        vals = {k: v["value"] for k, v in res.items()}
    if pairs is not None:
        problems = {p["q"] for p in pairs if pair_severity(p, turns)[0] is not None}
        vals["question_answered"] = not problems
    else:
        problems = None
    return {"values": vals, "pairs": pairs, "problems": problems, "seconds": time.time() - t0,
            "tokens": meta.get("completion_tokens", 0), "tokens_in": meta.get("prompt_tokens", 0),
            "cost_usd": meta.get("cost_usd", 0.0), "acc_verified": acc_verified}


# ---------- метрики ----------

def _pos(item: dict, v) -> bool:
    """Положительный класс: нарушение (check/pair = False), сигнал (flag = True). na и None — не положительный."""
    if v is None or v == "na":
        return False
    return bool(v) if item.get("kind") == "flag" else not v


def metrics(rows: list[dict], preds: list[dict], cl: dict, boot: int = 1000) -> dict:
    items = [i for i in cl["items"] if i.get("kind", "check") in ("check", "flag", "pair")]
    def calc(idx):
        per = {}
        for i in items:
            t = [_pos(i, rows[k]["labels"][i["id"]]) for k in idx]
            p = [_pos(i, preds[k]["values"].get(i["id"])) for k in idx]
            per[i["id"]] = binary_metrics(t, p)
        f1 = statistics.mean(m["f1"] for m in per.values())
        mae = statistics.mean(abs(score_from_labels(preds[k]["values"], cl) - score_from_labels(rows[k]["labels"], cl)) for k in idx)
        return per, f1, mae
    idx = list(range(len(rows)))
    per, f1, mae = calc(idx)
    rng = random.Random(0)
    f1s, maes = [], []
    for _ in range(boot):
        s = [rng.randrange(len(rows)) for _ in idx]
        _, a, b = calc(s)
        f1s.append(a)
        maes.append(b)
    f1s.sort(), maes.sort()
    lo, hi = int(0.025 * boot), int(0.975 * boot) - 1
    na_items = [i["id"] for i in cl["items"] if i.get("na_allowed")]
    na_pairs = [(rows[k]["labels"][c], preds[k]["values"].get(c)) for k in idx for c in na_items]
    out = {"macro_f1": f1, "macro_f1_ci": [f1s[lo], f1s[hi]], "score_mae": mae, "score_mae_ci": [maes[lo], maes[hi]],
           "exact_match": statistics.mean(all((preds[k]["values"].get(c) == v) for c, v in rows[k]["labels"].items()) for k in idx),
           "na_accuracy": statistics.mean((t == "na") == (p == "na") for t, p in na_pairs) if na_pairs else None,
           "sec_p50": statistics.median(p["seconds"] for p in preds), "tokens_avg": statistics.mean(p["tokens"] for p in preds), "tokens_in_avg": statistics.mean(p.get("tokens_in", 0) for p in preds),
           "cost_usd_avg": statistics.mean(p.get("cost_usd", 0.0) for p in preds),
           "per_item": per,
           "traffic": traffic_metrics([rows[k]["labels"] for k in idx], [preds[k]["values"] for k in idx], cl),
           "traffic_ui": traffic_metrics([rows[k]["labels"] for k in idx], [preds[k]["values"] for k in idx], cl,
                                         [({"accurate_info"} if preds[k].get("acc_verified") is False else set()) for k in idx])}
    if any(p.get("acc_verified") is not None for p in preds):
        t_ = [rows[k]["labels"].get("accurate_info") is False for k in idx]
        v_ = [bool(preds[k].get("acc_verified")) for k in idx]
        out["accurate_info_verified"] = binary_metrics(t_, v_)
    if all(p["problems"] is not None for p in preds):
        gold = [(k, q) for k in idx for q in gold_problem_pairs(rows[k])]
        pred = [(k, q) for k in idx for q in preds[k]["problems"]]
        tp = len(set(gold) & set(pred))
        pr = tp / len(pred) if pred else 1.0
        rc = tp / len(gold) if gold else 1.0
        allq_gold = {(k, p["q"]) for k in idx for p in rows[k]["pairs"]}
        allq_pred = {(k, p["q"]) for k in idx for p in (preds[k]["pairs"] or [])}
        tq = len(allq_gold & allq_pred)
        ans = [(next(p["a"] for p in rows[k]["pairs"] if p["q"] == q), next(p["a"] for p in preds[k]["pairs"] if p["q"] == q))
               for k, q in allq_gold & allq_pred]
        out["pairs"] = {"problem_precision": pr, "problem_recall": rc, "problem_f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0,
                        "problem_support": len(gold),
                        "question_recall": tq / len(allq_gold) if allq_gold else 1.0,
                        "question_precision": tq / len(allq_pred) if allq_pred else 1.0,
                        "answer_turn_accuracy": statistics.mean(a == b for a, b in ans) if ans else None}
    return out


def evaluate(split: str, modes: list[str], concurrency: int, limit: int, tag: str) -> list[dict]:
    cl = load_checklist()
    rows = [json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()]
    if split != "all":
        rows = [r for r in rows if r["split"] == split]
    if limit:
        rows = rows[:limit]
    llm = LLM()
    results = []
    for mode in modes:
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=1 if mode == "rules" else concurrency) as ex:
            preds = list(ex.map(lambda r: predict(r, mode, cl, llm), rows))
        m = metrics(rows, preds, cl)
        m.update(mode=mode, n=len(rows), wall_sec=round(time.time() - t0, 1),
                 errors=[{"id": r["id"], "traps": r["traps"], "acc_verified": p.get("acc_verified"),
                          "wrong": {c: [v, p["values"].get(c)] for c, v in r["labels"].items() if p["values"].get(c) != v}}
                         for r, p in zip(rows, preds)])
        results.append(m)
        print(f"== {mode}: F1 {m['macro_f1']:.2f} MAE {m['score_mae']:.2f} ({m['wall_sec']} с)", file=sys.stderr)
    md = to_markdown(results, llm.label, split, cl)
    print(md)
    REPORTS.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S") + f"-sales-{split}" + (f"-{tag}" if tag else "")
    (REPORTS / f"{stamp}.json").write_text(json.dumps({"model": llm.label, "split": split, "results": results},
                                                      ensure_ascii=False, indent=2, default=list), encoding="utf-8")
    (REPORTS / f"{stamp}.md").write_text(md, encoding="utf-8")
    return results


def to_markdown(results: list[dict], label: str, split: str, cl: dict) -> str:
    titles = {i["id"]: i["title"] for i in cl["items"]}
    L = [f"### Бенчмарк продаж ({split}, {results[0]['n']} диалогов, модель {label})", "",
         "| Режим | Macro-F1 [95% CI] | MAE оценки [95% CI] | Все пункты верно | «Не применимо» верно | Пары-проблемы F1 | p50, с |",
         "|---|---|---|---|---|---|---|"]
    for r in results:
        pf = f"{r['pairs']['problem_f1']:.2f}" if "pairs" in r else "—"
        na = f"{r['na_accuracy']:.0%}" if r["na_accuracy"] is not None else "—"
        L.append(f"| {r['mode']} | {r['macro_f1']:.2f} [{r['macro_f1_ci'][0]:.2f}–{r['macro_f1_ci'][1]:.2f}] | "
                 f"{r['score_mae']:.2f} [{r['score_mae_ci'][0]:.2f}–{r['score_mae_ci'][1]:.2f}] | {r['exact_match']:.0%} | {na} | {pf} | {r['sec_p50']:.1f} |")
    L += ["", "| Пункт (F1 / recall нарушений) | " + " | ".join(r["mode"] for r in results) + " |", "|---|" + "---|" * len(results)]
    for iid in results[0]["per_item"]:
        sup = results[0]["per_item"][iid]["support"]
        L.append(f"| {titles.get(iid, iid)} (n+={sup}) | " + " | ".join(
            f"{r['per_item'][iid]['f1']:.2f} / {r['per_item'][iid]['recall']:.2f}" for r in results) + " |")
    for r in results:
        if "accurate_info_verified" in r:
            m = r["accurate_info_verified"]
            L += ["", f"«Корректные цены», только подтверждённые кодом (critical, {r['mode']}): "
                      f"precision {m['precision']:.2f}, recall {m['recall']:.2f}, F1 {m['f1']:.2f} (n+={m['support']})."]
    hy = next((r for r in results if "pairs" in r and r["mode"] != "rules"), None)
    if hy:
        p = hy["pairs"]
        L += ["", f"Детектор «вопрос → ответ» ({hy['mode']}): найдено вопросов клиента {p['question_recall']:.0%} "
                  f"(точность {p['question_precision']:.0%}), реплика ответа верна в {p['answer_turn_accuracy']:.0%} случаев; "
                  f"поздние/неотвеченные вопросы: precision {p['problem_precision']:.2f}, recall {p['problem_recall']:.2f} "
                  f"(n={p['problem_support']})."]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "eval"])
    ap.add_argument("--split", default="test", choices=["dev", "test", "all"])
    ap.add_argument("--modes", default="rules,simple,hybrid")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.cmd == "build":
        rows = build()
        cl = load_checklist()
        print(f"{len(rows)} диалогов -> {OUT} (dev {sum(r['split'] == 'dev' for r in rows)}, test {sum(r['split'] == 'test' for r in rows)})")
        for i in cl["items"]:
            vals = [r["labels"].get(i["id"]) for r in rows]
            neg = sum(v is False for v in vals) if i.get("kind") != "flag" else sum(v is True for v in vals)
            print(f"  {i['id']:<20} {'нарушений' if i.get('kind') != 'flag' else 'сигналов '} {neg:>2}  na {sum(v == 'na' for v in vals):>2}")
        print("  ловушки:", dict(Counter(t for r in rows for t in r["traps"])))
    else:
        evaluate(a.split, a.modes.split(","), a.concurrency, a.limit, a.tag)


if __name__ == "__main__":
    main()
