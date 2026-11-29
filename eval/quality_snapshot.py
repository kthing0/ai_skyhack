"""Снимок качества релиза для экрана «Паспорт доверия»: точность и полнота агента по каждому пункту на эталонном наборе
(test, 24 диалога), среднее по прогонам. python -m eval.quality_snapshot v11  ->  data/quality_release.json"""
import glob
import json
import statistics
import sys
from pathlib import Path


def main() -> None:
    tag = sys.argv[1] if len(sys.argv) > 1 else "v11"
    runs = []
    for f in sorted(glob.glob(f"eval/reports/*sales-test-{tag}-run*.json")):
        runs += [x for x in json.load(open(f, encoding="utf-8"))["results"] if x["mode"] == "hybrid"]
    if not runs:
        raise SystemExit(f"нет отчётов для {tag}")
    mean = lambda xs: round(statistics.mean(xs), 3)
    items = {}
    for iid in runs[0]["per_item"]:
        ms = [r["per_item"][iid] for r in runs]
        items[iid] = {k: mean([m[k] for m in ms]) for k in ("precision", "recall", "f1")} | {"support": ms[0]["support"]}
    out = {"release": tag, "dataset": "36 написанных диалогов отдела продаж (test: 24), разметка по чек-листу",
           "runs": len(runs), "macro_f1": mean([r["macro_f1"] for r in runs]),
           "macro_f1_ci": [round(x, 2) for x in runs[0]["macro_f1_ci"]], "items": items,
           "price_verified": {k: mean([r["accurate_info_verified"][k] for r in runs]) for k in ("precision", "recall")}
           | {"support": runs[0]["accurate_info_verified"]["support"]},
           "pairs": {k: mean([r["pairs"][k] for r in runs]) for k in ("problem_precision", "problem_recall", "problem_f1")}
           | {"support": runs[0]["pairs"]["problem_support"]}}
    Path("data/quality_release.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"data/quality_release.json: {tag}, {len(runs)} прогона, macro-F1 {out['macro_f1']}")


if __name__ == "__main__":
    main()
