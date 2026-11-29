"""Метрика эффекта на разобранных звонках демо-стенда -> eval/reports/<время>-pilot-metrics.md (для слайдов «Польза» и «Пилот»).
python -m eval.pilot_metrics            (QA_DATA_DIR=... — другая папка данных)"""
import json
from datetime import datetime
from pathlib import Path

from app import storage
from app.pilot import compute


def main() -> None:
    calls = storage.list_calls()
    m = compute(calls)
    if not m:
        print("нет разобранных звонков с аудио")
        return
    by_emp: dict[str, list] = {}
    for c in calls:
        by_emp.setdefault(c["employee"], []).append(c)
    rows = "\n".join(f"| {e} | {''.join({'red': '🔴', 'yellow': '🟡', 'green': '🟢'}[c['color']] for c in cs)} | "
                     f"{compute(cs).get('full_listen_min', 0)} | {compute(cs).get('by_markers_min', 0)} |"
                     for e, cs in sorted(by_emp.items()))
    p = m["params"]
    practice = (f"| Сейчас: 5 случайных звонков на сотрудника целиком | {m['practice_min']} мин, проверено {m['practice_coverage']:.0%} звонков |\n"
                f"| С агентом: все звонки по меткам | {m['by_markers_min']} мин, проверено 100% звонков |\n"
                if m["practice_coverage"] < 1 else "")
    md = f"""### Эффект для руководителя (измерено на {m['calls']} разобранных звонках демо-стенда)

| Показатель | Значение |
|---|---|
| Прослушать все звонки целиком | **{m['full_listen_min']} мин** (в среднем {m['avg_call_min']} мин на звонок) |
| Проверить по меткам агента | **{m['by_markers_min']} мин** (в среднем {m['avg_review_sec']:.0f} с на звонок) |
| Звонки, куда «не нужно лезть» (зелёные) | **{m['green_share']:.0%}** |
| Ускорение проверки | **в {m['speedup']} раза** |
{practice}| На 100 звонков (пересчёт измеренных средних) | целиком {m['avg_call_min'] * 100 / 60:.1f} ч · по меткам {m['avg_review_sec'] * 100 / 3600:.1f} ч |

Модель затрат руководителя: интервал замечания + {p['context_sec']:.0f} с контекста + {p['decide_sec']:.0f} с на решение;
у пары «вопрос → ответ» ещё {p['answer_sec']:.0f} с на ответ; замечание без таймкода — {p['read_sec']:.0f} с; зелёный звонок — 0 с.
Длительности и таймкоды — фактические из разобранных записей; параметры модели затрат — допущение, подлежит замеру в пилоте.

| Сотрудник | Звонки | Целиком, мин | По меткам, мин |
|---|---|---|---|
{rows}
"""
    print(md)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    Path("eval/reports").mkdir(exist_ok=True)
    Path(f"eval/reports/{stamp}-pilot-metrics.md").write_text(md, encoding="utf-8")
    Path(f"eval/reports/{stamp}-pilot-metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
