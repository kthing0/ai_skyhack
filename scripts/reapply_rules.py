"""Пересчитать правила «факты → код» на уже разобранных звонках, без повторного вызова модели.

Факты (diag.facts), ценовые факты (diag.prices), пары «вопрос → ответ» (pairs) и реплики сохранены в каждом звонке,
поэтому после исправления правил в коде звонки пересчитываются за секунды. Пункты, решаемые правилами:
цена после акции, адрес, резюме, корректные цены. Остальные замечания модели не трогаются; решения руководителя
(статусы, отличные от pending) сохраняются.
python -m scripts.reapply_rules [--checklist checklists/skynet_mentor.yaml]
"""
import argparse
from pathlib import Path

from app import storage
from app.price_check import decide_accurate_info
from app.review import apply_fact_rules, build_findings, load_checklist, tariff_basis

RULED = ("price_after_promo", "address", "summary", "accurate_info")
ROOT = Path(__file__).resolve().parent.parent


def reapply(call: dict, checklist: dict) -> tuple[dict, list[str]]:
    turns, diag = call["turns"], call.get("diag") or {}
    items = {i["id"]: i for i in checklist["items"]}
    old = {c: [f for f in call["findings"] if f["criterion"] == c] for c in RULED if c in items}
    results = {}
    for c, fs in old.items():
        f = next((x for x in fs if x.get("source") == "agent"), None)
        why = (f or {}).get("why", "").removeprefix("сверить цену по справочнику: ")
        results[c] = {"value": False, "refs": f["turns"], "why": why} if f else {"value": True, "refs": [], "why": ""}
    if "price_after_promo" in call.get("na", []):
        results["price_after_promo"] = {"value": "na", "refs": [], "why": ""}
    apply_fact_rules(results, diag.get("facts") or {}, call.get("pairs") or [], turns)
    if "accurate_info" in results and "prices" in diag:
        results["accurate_info"] = decide_accurate_info(results["accurate_info"], diag["prices"], turns)
    sub = {**checklist, "items": [items[c] for c in results]}
    new, na, _ = build_findings(results, [], sub, turns, tariff_basis(diag))
    keep = [f for f in call["findings"] if f["criterion"] not in results or f["status"] != "pending" or f.get("source") == "manager"]
    taken = {(f["criterion"], tuple(f["turns"])) for f in keep}
    n = max([int(f["id"][1:]) for f in call["findings"] if f["id"][1:].isdigit()] + [0])
    added = []
    for f in new:
        if (f["criterion"], tuple(f["turns"])) in taken:
            continue
        n += 1
        f["id"] = f"f{n}"
        added.append(f)
    changed = sorted({f["criterion"] for f in call["findings"] if f not in keep} | {f["criterion"] for f in added})
    call["findings"] = sorted(keep + added, key=lambda f: (f["t_start"] if f.get("t_start") is not None else 1e9))
    call["na"] = sorted(set(call.get("na", [])) - {c for c in results if c not in na} | set(na))
    return storage.compute_call_state(call, checklist), changed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checklist", default=str(ROOT / "checklists" / "skynet_mentor.yaml"))
    a = ap.parse_args()
    cl = load_checklist(a.checklist)
    for call in storage.list_calls():
        before = call["color"]
        call, changed = reapply(call, cl)
        storage.save_call(call)
        print(f"{call['id']:<42} {before:>6} → {call['color']:<6} {call['score']:>4}  пересчитано: {', '.join(changed) or '—'}")


if __name__ == "__main__":
    main()
