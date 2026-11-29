"""Рабочее место руководителя группы продаж SkyNet.  Запуск:  .venv/bin/streamlit run app/ui.py

Экраны: Команда · Разбор звонка · Карточка оператора · Паспорт доверия · Загрузить звонки.
Данные предрасчитаны конвейером (scripts/process_calls.py) в data/calls/; решения руководителя — data/decisions.jsonl.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app import storage  # noqa: E402
from app.player import build_player_html, compact_audio, player_findings  # noqa: E402
from app import competency as compmod  # noqa: E402
from app import team as teamdir  # noqa: E402
from app.review import good_point_text, load_checklist  # noqa: E402

st.set_page_config(page_title="SkyNet · разбор звонков", page_icon=":material/call:", layout="wide")

# Статус звонка без эмодзи: в Markdown с HTML — ровная цветная точка (CSS ниже), в кнопках и списках — слово
STATUS_TXT = {"red": "Критично", "yellow": "Внимание", "green": "Норма"}
STATUS_MD = {"red": ":red[**Критично**]", "yellow": ":orange[**Внимание**]", "green": ":green[**Норма**]"}


def dot(color: str, big: bool = False) -> str:
    return f'<span class="dot dot-{color}{" dot-lg" if big else ""}" title="{STATUS_TXT.get(color, "")}"></span>'


st.markdown("""<style>
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin:0 4px 1px 0;vertical-align:middle}
.dot-lg{width:14px;height:14px;margin:0 8px 4px 0}
.dot-red{background:#e5484d}.dot-yellow{background:#e8a317}.dot-green{background:#6fb316}
.pill{display:inline-block;font-size:0.8rem;line-height:1.5;padding:0 8px;border-radius:0;background:#f2f2f2;color:#34374a}
.pend{color:#b45309;font-weight:600}.done{color:#7b7d85}
[data-testid="stMainBlockContainer"]{max-width:1180px;margin:0 auto;padding-top:2.2rem}
[data-testid="stSidebar"]{min-width:220px !important;max-width:220px !important}
[data-testid="stMetric"]{background:#fff;border:1px solid #e3e3e3;border-radius:0;padding:10px 14px}
[data-testid="stMetricLabel"] p{font-size:12px;color:#7b7d85}
[data-testid="stExpander"] details{border-radius:0}
h1{letter-spacing:-0.01em}
/* прямые углы везде, кроме круглых значков (точки статуса, переключатели) */
button,input,textarea,code,[data-baseweb="select"]>div,[data-baseweb="input"],[data-baseweb="textarea"],[data-testid="stExpander"] details,[data-testid="stPopoverBody"],[data-baseweb="popover"]>div,[data-testid="stButtonGroup"] button,[data-testid="stMarkdownContainer"] span[class*="badge"],[data-testid="stVerticalBlockBorderWrapper"],[data-testid="stAlert"]>div{border-radius:0 !important}
.st-key-note_bridge{position:absolute;left:-9999px;width:1px;height:1px;overflow:hidden}
.crm{display:flex;align-items:stretch;border:1px solid #e3e3e3;border-radius:0;background:#fff;margin:4px 0 10px}
.crm>div{padding:10px 16px;border-left:1px solid #e3e3e3;display:flex;flex-direction:column;justify-content:center}
.crm>div:first-child{border-left:0}
.crm .k{font-size:12px;color:#7b7d85;margin-bottom:2px}.crm .v{font-size:17px;font-weight:600;color:#222}
.crm .grow{flex:1}.crm .id{font:500 12px ui-monospace,SFMono-Regular,Menlo,monospace;color:#495256;background:#f2f2f2;border-radius:0;padding:1px 6px;margin-left:8px}
.sbadge{display:inline-block;font-size:14px;font-weight:700;padding:3px 10px;border-radius:0}
.sbadge.red{background:#fdeeee;color:#c62f34}.sbadge.yellow{background:#fff6dc;color:#9a6700}.sbadge.green{background:#eef6e3;color:#4a8a00}
.calls-row{padding:6px 10px;border-radius:0}.calls-row.cur{background:#eef6e3;box-shadow:inset 0 0 0 1px #bcdc92}
.muted{color:#7b7d85;font-size:0.85rem}
.kv-h{font-size:12px;color:#7b7d85;margin:10px 0 4px;text-transform:none}
.kv{display:flex;justify-content:space-between;align-items:baseline;gap:10px;font-size:13px;line-height:1.35;padding:5px 0;border-bottom:1px solid #f0f0f0}
.kv span:first-child{color:#34374a}.kv b{white-space:nowrap;font-variant-numeric:tabular-nums}
[class*="st-key-tile_"] [data-testid="stMarkdownContainer"]{padding-bottom:4px}
.tile-top+.muted{margin-top:3px;line-height:1.4}
.st-key-cklist [data-testid="stHorizontalBlock"]{border-bottom:1px solid #eeeeee;padding:4px 0;gap:12px}
.st-key-cklist [data-testid="stHorizontalBlock"]:last-child{border-bottom:0}
.st-key-cklist button[kind="tertiary"]{padding:0;min-height:0}
.ck-pill{display:inline-block;font-size:12px;font-weight:600;padding:1px 8px;border-radius:0;text-align:center}
.ck-t{font-weight:600}.ck-w{font-size:13px;font-variant-numeric:tabular-nums;white-space:nowrap}
.ck-d{color:#7b7d85;font-size:0.85rem;line-height:1.4}
.ck-pill.ck-ok{background:#eef6e3;color:#4a8a00}.ck-ok .ck-t,.ck-w.ck-ok{color:#2f5d00}
.ck-pill.ck-bad{background:#fdeeee;color:#c62f34}.ck-bad .ck-t,.ck-w.ck-bad{color:#b3261e}
.ck-pill.ck-warn{background:#fff6dc;color:#9a6700}.ck-warn .ck-t,.ck-w.ck-warn{color:#8a5a00}
.ck-pill.ck-na{background:#f2f2f2;color:#7b7d85}.ck-na .ck-t,.ck-w.ck-na{color:#7b7d85;font-weight:500}.num{font-variant-numeric:tabular-nums}
.empid{font:500 12px ui-monospace,SFMono-Regular,Menlo,monospace;color:#495256;background:#f2f2f2;border-radius:0;padding:1px 6px}
.st-key-emp_list [data-testid="stHorizontalBlock"],.st-key-call_list [data-testid="stHorizontalBlock"]{border-bottom:1px solid #eeeeee;padding:2px 0}
[class*="st-key-tile_"]{position:relative;border:1px solid #e3e3e3;border-radius:0;padding:10px 14px;background:#fff;
  transition:border-color .12s,background .12s}
[class*="st-key-tile_"]:hover{border-color:#6fb316;background:#fafdf6}
[class*="st-key-open_tile_"]{position:absolute !important;inset:0;width:100% !important;height:100% !important;z-index:5;margin:0 !important}
[class*="st-key-open_tile_"] [data-testid="stButton"],[class*="st-key-open_tile_"] button{width:100%;height:100%}
[class*="st-key-open_tile_"] button{opacity:0;cursor:pointer}
.tile-top{display:flex;gap:14px;align-items:baseline;flex-wrap:wrap}
.recname{font:600 14px ui-monospace,SFMono-Regular,Menlo,monospace;color:#222}
.st-chip{font-size:12px;font-weight:600;padding:1px 8px;border-radius:0}
.st-chip.red{background:#fdeeee;color:#c62f34}.st-chip.yellow{background:#fff6dc;color:#9a6700}.st-chip.green{background:#eef6e3;color:#4a8a00}
.st-key-emp_list button[kind="tertiary"] p,.st-key-call_list button[kind="tertiary"] p{font-weight:600}
</style>""", unsafe_allow_html=True)
SEV = {"critical": ":red-badge[критично]", "minor": ":orange-badge[некритично]"}
STATUS = {"pending": ":gray-badge[ждёт решения]", "confirmed": ":green-badge[подтверждено]",
          "edited": ":blue-badge[уточнено]", "rejected": ":gray-badge[снято]"}
SCREENS = ["Команда", "Сотрудник", "Разбор звонка", "Карточка оператора", "Паспорт доверия", "Загрузить звонки"]


import os  # noqa: E402
from html import escape as html_escape  # noqa: E402

DEFAULT_CL = os.getenv("QA_CHECKLIST", "skynet_mentor")  # чек-лист ментора SkyNet; sales — наш черновик


@st.cache_resource
def checklist(name: str = DEFAULT_CL) -> dict:
    path = ROOT / "checklists" / f"{name}.yaml"
    return load_checklist(path if path.exists() else ROOT / "checklists" / "sales.yaml")


def cl_for(call: dict | None) -> dict:
    """Каждый звонок разобран по своему чек-листу (поле checklist) — им же пересчитываем оценку."""
    return checklist((call or {}).get("checklist") or DEFAULT_CL)


CL = checklist()
TITLES = {i["id"]: i["title"] for name in ("sales", "skynet_mentor") for i in checklist(name)["items"]}
TITLES.update({i["id"]: i["title"] for i in CL["items"]})


def plural(n: int, one: str, few: str, many: str) -> str:
    n = abs(n) % 100
    return many if 11 <= n <= 14 else one if n % 10 == 1 else few if 2 <= n % 10 <= 4 else many


def mmss(t: float | None) -> str:
    return "—" if t is None else f"{int(t // 60):02d}:{int(t % 60):02d}"


def goto(screen: str, call_id: str | None = None, seek: float | None = None) -> None:
    st.session_state["screen"] = screen
    if call_id:
        st.session_state["call_id"] = call_id
        for k in ("pick_call", "pick_card"):  # выпадающий список помнит свой выбор — переключаем и его
            st.session_state[k] = call_id
        if seek is None and call_id != st.session_state.get("seek_call"):
            st.session_state.pop("seek", None)
        st.session_state["seek_call"] = call_id
    if seek is not None:
        st.session_state["seek"] = max(0.0, seek - 2)
        st.session_state["nonce"] = st.session_state.get("nonce", 0) + 1


from app.feedback import TEXT_ONLY, needs_listening, train_stats  # noqa: E402,F401  (общая логика с API)
from app import feedback as fbmod  # noqa: E402


def feedback_text(emp: str, calls: list[dict], period: str, only_confirmed: bool) -> str:
    return fbmod.feedback_text(emp, calls, period, CL, only_confirmed)


def goto_emp(emp: str) -> None:
    st.session_state.update(screen="Сотрудник", emp=emp, emp_calls_page=0)


def competency(call: dict, criterion: str) -> str:
    item = next((i for i in cl_for(call)["items"] if i["id"] == criterion), None)
    return (item or {}).get("skynet_competency", "")


def audio_status(call: dict) -> str:
    """Как получены реплики и роли — и честно, если сработал запасной режим."""
    a = call.get("asr") or {}
    m, sep = a.get("roles_method"), a.get("voice_separation")
    if m == "stereo":
        return ""  # стерео — штатный режим, роли по каналам: в шапке не показываем
    if m == "voice":
        return f":green-badge[Моно: роли по голосу (ECAPA), различимость {sep}]"
    if m == "llm":
        return ":orange-badge[Моно: голоса различимы слабо — роли определены по тексту (запасной режим)]"
    if m == "pauses":
        return ":red-badge[Моно: роли по паузам (запасной режим) — проверьте расшифровку]"
    return ":gray-badge[Текстовый диалог]"


def completeness_status(call: dict) -> str:
    c = (call.get("asr") or {}).get("completeness")
    if not c:
        return ""
    lost = c.get("lost") or []
    if lost or c.get("coverage", 1) < 0.97:
        where = ", ".join(f"{mmss(a)}–{mmss(b)}" for a, b in lost[:3])
        return f":orange-badge[расшифровано {c['coverage']:.0%} речи{': не распознано ' + where if where else ''} — сверьте с записью]"
    rec = c.get("recovered") or []
    return (f":green-badge[расшифровано {c['coverage']:.0%} речи]"
            + (f" :blue-badge[восстановлено выпавших отрезков: {len(rec)}]" if rec else "")
            + (f" :gray-badge[исправлено терминов: {c['normalized']}]" if c.get("normalized") else ""))


def call_warnings(call: dict) -> str:
    """Для руководителя — только то, что требует внимания: запасной режим ролей, неполная расшифровка, сбой модели."""
    parts = []
    a = call.get("asr") or {}
    if a.get("roles_method") in ("llm", "pauses"):
        parts.append(audio_status(call))
    c = a.get("completeness") or {}
    if c and (c.get("lost") or c.get("coverage", 1) < 0.97):
        parts.append(completeness_status(call))
    miss = (call.get("diag") or {}).get("missing_items") or []
    if miss:
        parts.append(":gray-badge[Не оценено: " + ", ".join(TITLES.get(i, i) for i in miss) + "]")
    if (call.get("diag") or {}).get("coach_error"):
        parts.append(":gray-badge[Выжимка не сформирована]")
    return "  ".join(p for p in parts if p)


def checklist_status(call: dict) -> str:
    """«Не применимо» и «не оценено» — отдельно от «выполнено», чтобы не прятать нехватку данных."""
    parts = []
    if call.get("na"):
        names = ", ".join(TITLES.get(i, i) for i in call["na"])
        parts.append(f'<span class="pill" title="{html_escape(names)}">Не применимо: {len(call["na"])}</span>')
    miss = (call.get("diag") or {}).get("missing_items") or []
    if miss:
        parts.append(" ".join(f":gray-badge[Пункт не оценён: {TITLES.get(i, i)}]" for i in miss)
                     + " :gray[(модель не ответила и после повтора — пункт исключён из оценки)]")
    if (call.get("diag") or {}).get("coach_error"):
        parts.append(":gray-badge[Выжимка не сформирована (сбой модели)]")
    return "  ".join(parts)


def last5(calls: list[dict]) -> list[dict]:
    return sorted(calls, key=lambda c: c["id"])[-5:]


# ---------- навигация ----------
# ссылка на конкретный звонок: ?screen=Разбор звонка&call=ivanov/2026-11-27_1432 (читается один раз за сессию)
if "qp_done" not in st.session_state:
    st.session_state["qp_done"] = True
    qp = st.query_params
    if qp.get("screen") in SCREENS:
        st.session_state["screen"] = qp["screen"]
    if qp.get("call"):
        st.session_state["call_id"] = qp["call"]
st.session_state.setdefault("screen", SCREENS[0])
with st.sidebar:
    st.markdown("### :green[SkyNet] · разбор звонков")
    st.radio("Экран", SCREENS, key="screen", label_visibility="collapsed")
    st.divider()
    st.caption("Данные звонков учебные. Тарифы — skynet.ru, просмотр 27.11.2026.")
    st.caption(f"Чек-лист: {CL['name']}")
    from app.llm import LLM, PROFILES
    st.caption(f"Модель разбора: {LLM().human_label}")
    with st.expander("Модель разбора (отладка)"):
        st.caption("Действует для новых разборов в этом процессе. Ключ хранится только в памяти сервера, на диск не "
                   "пишется; после перезапуска — снова из .env. API (порт 8000) настраивается своим .env.")
        cur = os.getenv("LLM_PROFILE", "gigachat")
        prof = st.selectbox("Профиль", list(PROFILES), index=list(PROFILES).index(cur) if cur in PROFILES else 0,
                            format_func=lambda k: {"gigachat": "GigaChat (облако Сбера)", "claude": "Claude (Anthropic)",
                                                   "local": "Qwen локально (Ollama)"}.get(k, k))
        model = st.text_input("Модель", value=os.getenv("LLM_MODEL", ""),
                              placeholder=PROFILES[prof].get("model", ""), help="Пусто — модель профиля по умолчанию")
        key_name = {"gigachat": "GIGACHAT_CREDENTIALS", "claude": "ANTHROPIC_API_KEY"}.get(prof)
        key = st.text_input(f"Ключ ({key_name})", type="password", placeholder="не менять") if key_name else ""
        if st.button("Применить", width="stretch"):
            os.environ["LLM_PROFILE"] = prof
            if model.strip():
                os.environ["LLM_MODEL"] = model.strip()
            else:
                os.environ.pop("LLM_MODEL", None)
            if key_name and key.strip():
                os.environ[key_name] = key.strip()
            if prof == "claude":  # с ключом — API, без ключа — установленный Claude Code
                PROFILES["claude"]["provider"] = "anthropic" if os.getenv("ANTHROPIC_API_KEY") else "claude_cli"
            st.toast(f"Модель разбора: {LLM().human_label}")
            st.rerun()

storage.seed_demo_if_empty()  # первый запуск из публичного репозитория — демо-набор
calls_all = storage.list_calls()
TEAM = teamdir.load()
NAME = lambda slug: teamdir.emp_name(slug, TEAM)  # noqa: E731
LABEL = lambda c, with_emp=False: teamdir.call_label(c, TEAM, with_emp)  # noqa: E731
by_emp: dict[str, list[dict]] = {}
for c in calls_all:
    by_emp.setdefault(c["employee"], []).append(c)


# ---------- 1. Команда ----------
def screen_team() -> None:
    st.title("Команда")
    st.caption("Начните с сотрудников с меткой «Приоритет»: откройте красный звонок, прослушайте отмеченные "
               "моменты и подтвердите или снимите замечания. Подтверждённые попадут в карточку оператора.")
    if not calls_all:
        st.info("Звонков пока нет. Загрузите записи на экране «Загрузить звонки» или запустите `python -m scripts.process_calls`.")
        return
    reds = sum(c["color"] == "red" for c in calls_all)
    flagged = [e for e, cs in by_emp.items() if sum(c["color"] == "red" for c in last5(cs)) >= 3]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Сотрудников", len([e for e in by_emp if e != "mentor"]))
    c2.metric("Звонков разобрано", len(calls_all))
    c3.metric("Красных звонков", f"{reds} ({reds / len(calls_all):.0%})")
    c4.metric("Требуют разбора сегодня", len(flagged), help="Правило руководителя: ≥ 3 красных из последних 5 звонков")
    from app.pilot import compute as pilot_compute

    pm = pilot_compute(calls_all)
    if pm:
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Слушать всё целиком", f"{pm['full_listen_min']} мин")
        k2.metric("Проверить по меткам", f"{pm['by_markers_min']} мин",
                  help="Интервал замечания + 4 с контекста + 10 с на решение; ответ в паре +8 с; без таймкода 10 с; зелёный звонок 0 с")
        k3.metric("Без замечаний", f"{pm['green_share']:.0%}", help="Доля зелёных звонков")
        no_listen = sum(not needs_listening(c) for c in calls_all) / len(calls_all)
        k4.metric("Можно не слушать", f"{no_listen:.0%}",
                  help="Зелёные + жёлтые, где замечания проверяются по цитате без прослушивания: неполное резюме, "
                       "обращение по имени, приветствие")
        k5.metric("Ускорение проверки", f"×{pm['speedup']}" if pm["speedup"] else "—")

    st.subheader("Сотрудники")
    team = teamdir.load()
    q = st.text_input("Поиск сотрудника", key="emp_q", placeholder="ФИО или ID, например «Петров» или «OP-112»",
                      icon=":material/search:", label_visibility="collapsed").strip().lower()
    rows = []
    for emp, cs in by_emp.items():
        eid = teamdir.emp_id(emp, team)
        if q and q not in NAME(emp).lower() and q not in eid.lower():
            continue
        alerts = sum(c["color"] != "green" and any(f.get("status") == "pending" for f in storage.active_findings(c)) for c in cs)
        rows.append({"emp": emp, "id": eid, "alerts": alerts, "red": any(c["color"] == "red" for c in cs),
                     "flag": emp in flagged, "l5": last5(cs), "avg": sum(c.get("score", 0) for c in cs) / len(cs), "n": len(cs)})
    rows.sort(key=lambda r: (r["emp"] == "mentor", not r["flag"], -r["alerts"], NAME(r["emp"])))
    PAGE = 12  # сотни сотрудников: постранично, приоритетные сверху
    pages = max(1, -(-len(rows) // PAGE))
    page = min(st.session_state.get("emp_page", 0), pages - 1)
    if not rows:
        st.caption("Никого не нашли — проверьте ФИО или ID")
    with st.container(key="emp_list"):
        hdr = st.columns([4, 2, 4, 3, 2])
        for col, t in zip(hdr, ["Сотрудник", "ID", "Ждут решения", "Последние 5 звонков", "Средняя оценка"]):
            col.caption(t)
        for r in rows[page * PAGE:(page + 1) * PAGE]:
            col = st.columns([4, 2, 4, 3, 2], vertical_alignment="center")
            col[0].button(NAME(r["emp"]), key=f"emp_{r['emp']}", type="tertiary", on_click=goto_emp, args=(r["emp"],),
                          help="Открыть профиль: звонки, поиск, фильтр по дате")
            col[1].markdown(f'<span class="empid">{r["id"]}</span>' if r["id"] else '<span class="muted">—</span>', unsafe_allow_html=True)
            n = r["alerts"]
            col[2].markdown(((":red-badge" if r["red"] else ":orange-badge") + f"[{n} {plural(n, 'звонок', 'звонка', 'звонков')}]"
                             if n else ":gray[всё разобрано]") + ("  :blue-badge[Приоритет (≥3/5)]" if r["flag"] else ""))
            col[3].markdown("".join(dot(c["color"]) for c in r["l5"]) + f' <span class="muted">· звонков {r["n"]}</span>',
                            unsafe_allow_html=True)
            col[4].markdown(f'<span class="num">{r["avg"]:.1f}/10</span>', unsafe_allow_html=True)
    if pages > 1:
        nav = st.columns([1, 2, 1, 6])
        nav[0].button("←", key="emp_prev", disabled=page == 0, on_click=lambda: st.session_state.update(emp_page=page - 1))
        nav[1].caption(f"стр. {page + 1} из {pages} · всего {len(rows)}")
        nav[2].button("→", key="emp_next", disabled=page >= pages - 1, on_click=lambda: st.session_state.update(emp_page=page + 1))

    st.subheader("Топ ошибок группы")
    st.caption("Частые критичные нарушения с переходом к примеру")
    crit_calls: dict[str, list[dict]] = {}
    for c in calls_all:
        for crit in {f["criterion"] for f in storage.active_findings(c) if f["severity"] == "critical"}:
            crit_calls.setdefault(crit, []).append(c)
    if crit_calls:
        top = sorted(crit_calls.items(), key=lambda kv: (-len(kv[1]), -len({c["employee"] for c in kv[1]})))[:3]
        for crit, cs in top:
            example = max(cs, key=lambda c: sum(f["severity"] == "critical" for f in storage.active_findings(c)))
            emps = {c["employee"] for c in cs}
            cols = st.columns([5, 3])
            cols[0].markdown(f"**{TITLES.get(crit, crit)}** — {len(cs)} {plural(len(cs), 'звонок', 'звонка', 'звонков')}, "
                             f"{len(emps)} {plural(len(emps), 'сотрудник', 'сотрудника', 'сотрудников')}")
            cols[1].button(f"Пример: {LABEL(example, True)}", key=f"agenda_{crit}",
                           on_click=goto, args=("Разбор звонка", example["id"]), width="stretch")
    else:
        st.success("Критичных замечаний нет")


# ---------- 1б. Профиль сотрудника ----------
def call_date(c: dict):
    import datetime as _dt
    import re as _re
    m = _re.search(r"(\d{4})-(\d{2})-(\d{2})_", c["id"])
    return _dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None


def screen_emp() -> None:
    team = teamdir.load()
    emps = sorted(by_emp, key=lambda e: (e == "mentor", NAME(e)))
    emp = st.session_state.get("emp")
    if emp not in by_emp:
        st.title("Сотрудник")
        st.selectbox("Сотрудник", emps, index=None, placeholder="Начните вводить ФИО или ID…", key="emp_pick",
                     format_func=lambda e: NAME(e) + (f" · {teamdir.emp_id(e, team)}" if teamdir.emp_id(e, team) else ""),
                     on_change=lambda: goto_emp(st.session_state["emp_pick"]) if st.session_state.get("emp_pick") else None)
        return  # выбор — в колбэке: менять экран после отрисовки меню Streamlit не даёт
    cs_all = sorted(by_emp[emp], key=lambda c: c["id"], reverse=True)
    eid = teamdir.emp_id(emp, team)
    st.button("← Команда", type="tertiary", on_click=goto, args=("Команда",))
    alerts = [c for c in cs_all if c["color"] != "green" and any(f["status"] == "pending" for f in storage.active_findings(c))]
    flagged = sum(c["color"] == "red" for c in last5(cs_all)) >= 3
    st.markdown(f"## {html_escape(NAME(emp))}" + (f' <span class="empid">ID: {eid}</span>' if eid else ""), unsafe_allow_html=True)
    st.markdown((f":red-badge[{len(alerts)} {plural(len(alerts), 'звонок ждёт', 'звонка ждут', 'звонков ждут')} решения]" if alerts
                 else ":gray[Все звонки разобраны]") + ("  :blue-badge[Приоритет (≥3/5)]" if flagged else ""))

    main, side = st.columns([3, 1], gap="large")
    with side:  # маленький виджет навигации
        with st.container(border=True):
            st.markdown('<div class="kv-h">Фильтр</div>', unsafe_allow_html=True)
            status = st.pills("Статус", ["Все", "Ждут решения", "Критично", "Внимание", "Норма"], default="Все",
                              key=f"emp_status_{emp}", label_visibility="collapsed") or "Все"
            avg = sum(c.get("score", 0) for c in cs_all) / len(cs_all)
            st.markdown('<div class="kv-h">Сводка</div>'
                        f'<div class="kv"><span>Звонков</span><b>{len(cs_all)}</b></div>'
                        f'<div class="kv"><span>Средняя оценка</span><b>{avg:.1f}/10</b></div>'
                        f'<div class="kv"><span>Последние 5</span><span>{"".join(dot(c["color"]) for c in reversed(last5(cs_all)))}</span></div>',
                        unsafe_allow_html=True)
            ts = train_stats(cs_all)
            titles = {i["id"]: i["title"] for i in CL["items"]}
            st.markdown('<div class="kv-h">Что тренировать · в скольких звонках</div>'
                        + ("".join(f'<div class="kv"><span>{html_escape(titles.get(k, k))}</span><b>{v["n"]}/{len(cs_all)}</b></div>'
                                   for k, v in ts[:5]) if ts else '<div class="kv"><span>Замечаний нет</span></div>'),
                        unsafe_allow_html=True)
    with main:
        top = st.columns([8, 1], vertical_alignment="bottom")
        q = top[0].text_input("Поиск по звонкам", key=f"emp_q_{emp}", icon=":material/search:", label_visibility="collapsed",
                              placeholder="Поиск: дата, тариф, адрес, замечание…").strip().lower()
        import datetime as _dt
        today = _dt.date.today()
        with top[1].popover(":material/calendar_month:", help="Период звонков; конец периода — сегодня"):
            per = st.date_input("Период", value=(today - _dt.timedelta(days=6), today), key=f"emp_day_{emp}",
                                format="DD.MM.YYYY", max_value=today)
            st.caption("Записи без даты в имени (например, записи ментора) показываются всегда")
        d0, d1 = (per if isinstance(per, (tuple, list)) and len(per) == 2 else (per[0], per[0]) if per else (None, None))
        cs = cs_all
        if d0:
            cs = [c for c in cs if call_date(c) is None or d0 <= call_date(c) <= d1]
        if status != "Все":
            want = {"Критично": "red", "Внимание": "yellow", "Норма": "green"}.get(status)
            cs = [c for c in cs if (c["color"] == want if want else c in alerts)]
        if q:
            def hay(c):
                return " ".join([LABEL(c), " ".join(c.get("summary") or []),
                                 " ".join(f.get("title", "") + " " + f.get("why", "") for f in c["findings"])]).lower()
            cs = [c for c in cs if q in hay(c)]
        st.caption(f"Найдено звонков: {len(cs)}" + (f" · {d0:%d.%m.%Y} – {d1:%d.%m.%Y}" if d0 else ""))
        with st.expander("Сводка для сотрудника за период — текст, который можно отправить"):
            per_calls = [c for c in cs_all if c in cs] if cs else []
            only_conf = st.toggle("Только подтверждённые руководителем замечания", value=False, key=f"fb_conf_{emp}")
            period = f"за {d0:%d.%m} – {d1:%d.%m.%Y}" if d0 else "за всё время"
            if per_calls:
                txt = feedback_text(emp, per_calls, period, only_conf)
                st.text_area("Текст", txt, height=260, key=f"fb_{emp}_{only_conf}_{len(per_calls)}", label_visibility="collapsed")
                st.download_button("Скачать .txt", txt, file_name=f"feedback_{emp}.txt", mime="text/plain")
                st.caption("Период — как в календаре выше (по умолчанию неделя). Строится по замечаниям агента и решениям "
                           "руководителя, без модели: цифры и примеры взяты из разборов.")
            else:
                st.caption("За выбранный период звонков нет.")
        PAGE = 15
        pages = max(1, -(-len(cs) // PAGE))
        page = min(st.session_state.get("emp_calls_page", 0), pages - 1)
        for n_, c in enumerate(cs[page * PAGE:(page + 1) * PAGE]):
            k = sum(f["status"] == "pending" for f in storage.active_findings(c))
            first = (c.get("summary") or [""])[0]
            with st.container(key=f"tile_{n_}"):  # вся плитка — ссылка на разбор
                state = (f'<span class="pend">ждёт решения · {k}</span>' if k and c["color"] != "green"
                         else '<span class="done">разобран</span>')
                st.markdown(f'<div class="tile-top"><span class="recname">{html_escape(teamdir.record_name(c, team))}</span>'
                            f'<span class="st-chip {c["color"]}">{STATUS_TXT[c["color"]]}</span>'
                            f'<span class="muted num">{html_escape(teamdir.call_when(c, team))} · {mmss(c.get("duration"))} · '
                            f'оценка {c.get("score", "—")}/10</span>{state}</div>'
                            + (f'<div class="muted">{html_escape(first[:140])}</div>' if first else ""), unsafe_allow_html=True)
                st.button("Открыть разбор", key=f"open_tile_{c['id']}", on_click=goto, args=("Разбор звонка", c["id"]))
        if pages > 1:
            nav = st.columns([1, 2, 1, 6])
            nav[0].button("←", key="calls_prev", disabled=page == 0,
                          on_click=lambda: st.session_state.update(emp_calls_page=page - 1))
            nav[1].caption(f"стр. {page + 1} из {pages}")
            nav[2].button("→", key="calls_next", disabled=page >= pages - 1,
                          on_click=lambda: st.session_state.update(emp_calls_page=page + 1))


# ---------- 2. Разбор звонка ----------
def pick_call(key: str) -> dict | None:
    if not calls_all:
        st.info("Звонков пока нет.")
        return None
    by_id = {c["id"]: c for c in calls_all}
    ids = [c["id"] for c in sorted(calls_all, key=lambda c: (NAME(c["employee"]), c["id"]))]
    cur = st.session_state.get("call_id", ids[0])
    idx = ids.index(cur) if cur in ids else 0
    cid = st.selectbox("Звонок", ids, index=idx, key=key,
                       format_func=lambda i: f"{STATUS_TXT[by_id[i]['color']]} · {LABEL(by_id[i], True)} · оценка {by_id[i].get('score', '—')}")
    if cid != st.session_state.get("call_id"):
        st.session_state["call_id"] = cid
        st.session_state.pop("seek", None)
    return storage.load_call(cid)


def delete_call(call_id: str) -> None:
    dst = storage.delete_call(call_id)
    for k in ("call_id", "pick_call", "pick_card", "seek", "seek_call"):
        st.session_state.pop(k, None)
    st.session_state["screen"] = "Команда"
    st.toast(f"Звонок удалён из кабинета. Файлы — в архиве {dst.relative_to(storage.DATA_DIR.parent) if storage.DATA_DIR.parent in dst.parents else dst}")


def decide(call_id: str, fid: str, action: str, comment: str, **kw) -> None:
    call = storage.decide(call_id, fid, action, comment, cl_for(storage.load_call(call_id)), **kw)
    f = next(x for x in call["findings"] if x["id"] == fid)
    msg = {"confirmed": "Замечание подтверждено", "edited": "Замечание уточнено", "rejected": "Замечание снято"}[action]
    st.toast(f"{msg}. Решение сохранено и учтено в паспорте доверия. Звонок: {STATUS_TXT[call['color']]}, оценка {call['score']}")


def finding_card(call: dict, f: dict) -> None:
    rejected = f["status"] == "rejected"
    with st.container(border=True):
        head = st.columns([6, 2])
        title = f"~~{f['title']}~~" if rejected else f"**{f['title']}**"
        comp = competency(call, f["criterion"])
        item = next((i for i in cl_for(call)["items"] if i["id"] == f["criterion"]), None)
        head[0].markdown(f"{title} {SEV.get(f['severity'], '')} {STATUS.get(f['status'], '')}"
                         + ("  :violet-badge[добавил руководитель]" if f.get("source") == "manager" else "")
                         + (f"  :gray-badge[бланк SkyNet: {comp}]" if comp else ""),
                         help=("Что проверяется: " + " ".join(str(item["definition"]).split())) if item and item.get("definition") else None)
        if f.get("t_start") is not None and call.get("audio"):
            head[1].button(mmss(f['t_start']), icon=":material/schedule:", key=f"seek_{f['id']}", on_click=goto,
                           args=("Разбор звонка", call["id"], f["t_start"]), width="stretch")
        st.markdown(f"{f['why']}" + (f"  \n:violet[↳ ответ на {mmss(f['linked_t'])}"
                                     + (f", +{f['lag_sec']:.0f} с" if f.get("lag_sec") else "") + "]" if f.get("linked_t") else ""))
        if f.get("turns"):
            by = {t["idx"]: t for t in call["turns"]}
            agree = f["criterion"] == "price_after_promo"  # ссылка на реплику клиента здесь — момент его согласия
            who = lambda t: "Специалист" if t["role"] == "operator" else ("Клиент соглашается" if agree else "Клиент")  # noqa: E731
            quotes = [f"{mmss(by[k].get('start')) + ' · ' if by[k].get('start') is not None else ''}{who(by[k])}: «{by[k]['text']}»"
                      for k in f["turns"] if k in by]
            st.caption("  \n".join(quotes))
        ref = f.get("tariff_ref")
        if ref and ref.get("url"):
            name = f"«{ref['name']}» — " if ref.get("name") else ""
            st.caption(f"Основание: тарифы skynet.ru, {name}[ссылка]({ref['url']}), просмотр {ref.get('fetched_at', '—')}")
            if ref.get("assumption") and f["criterion"] in ("price_after_promo", "accurate_info"):
                if "1000" in str(ref.get("name", "")):
                    st.caption(":orange-badge[допущение] :orange[цена после акции для 1000 Мбит/с взята по аналогии с 100 и 400 — "
                               "уточнить у SkyNet]")
                else:
                    st.caption("После 120 дней акции тариф переходит в T-100 / T-400; по умолчанию — абонемент на 90 дней "
                               "(800 ₽ / 950 ₽ в месяц, страницы T-тарифов skynet.ru и диалоги ментора).")
        if f.get("comment"):
            st.markdown(f":blue[Комментарий руководителя: {f['comment']}]")
        if f.get("source") != "manager":
            comment = st.text_input("Комментарий", key=f"c_{call['id']}_{f['id']}", label_visibility="collapsed",
                                    placeholder="Комментарий руководителя (необязательно)")
            b = st.columns(3)
            b[0].button("Подтвердить", key=f"ok_{f['id']}", on_click=decide, args=(call["id"], f["id"], "confirmed", comment),
                        disabled=f["status"] == "confirmed", width="stretch")
            b[2].button("Снять", key=f"rej_{f['id']}", on_click=decide, args=(call["id"], f["id"], "rejected", comment),
                        disabled=rejected, width="stretch")
            with b[1].popover("Уточнить", width="stretch"):
                sev = st.radio("Критичность", ["critical", "minor"], index=0 if f["severity"] == "critical" else 1,
                               key=f"sev_{f['id']}", format_func=lambda s: "критично" if s == "critical" else "некритично")
                why = st.text_area("Формулировка", f["why"], key=f"why_{f['id']}")
                st.button("Сохранить", key=f"ed_{f['id']}", on_click=decide,
                          args=(call["id"], f["id"], "edited", comment), kwargs={"severity": sev, "why": why})


def score_badge(name: str, v: float | None) -> str:
    if v is None:
        return f":gray-badge[{name}: —]"
    color = "green" if v >= 4.5 else "orange" if v >= 3 else "red"
    return f":{color}-badge[{name}: {v:g}]"


SHORT = {"Эмпатия / Управление и фокус": "Эмпатия и управление", "Стрессоустойчивость (видимая часть)": "Стрессоустойчивость"}


def competency_line(scores: dict) -> str:
    return " ".join(score_badge(SHORT.get(c, c), v) for c, v in scores.items())


def checklist_block(call: dict) -> None:
    """Все пункты чек-листа: статус, где выполнено или что не так, таймкод (кликабельный), вес в баллах и расчёт оценки."""
    by = {t["idx"]: t for t in call["turns"]}
    checks = call.get("checks") or {}
    miss = set((call.get("diag") or {}).get("missing_items") or [])
    na = set(call.get("na") or [])
    rows, ok, total_w, got_w, n_app = [], 0, 0, 0, 0   # (kind, pill, title, detail, t, weight_text)
    for i in cl_for(call)["items"]:
        if i.get("kind") == "flag":
            continue
        w = i.get("weight", storage.WEIGHT.get(i.get("severity", "minor"), 1))
        fs = [f for f in call["findings"] if f["criterion"] == i["id"]]
        active = [f for f in fs if f["status"] != "rejected"]
        if i["id"] in na and not active:
            rows.append(("na", "Не применимо", i["title"], "пункт не относится к этому звонку", None, "—"))
            continue
        n_app += 1
        total_w += w
        if i["id"] in miss and not active:
            got_w += w
            rows.append(("na", "Не оценён", i["title"], "модель не ответила — в оценке засчитан как выполненный", None, f"{w} из {w}"))
            continue
        if active:
            crit = any(f["severity"] == "critical" for f in active)
            t = next((f["t_start"] for f in active if f.get("t_start") is not None), None)
            rows.append(("bad" if crit else "warn", "Критично" if crit else "Некритично", i["title"],
                         html_escape(active[0]["why"]), t, f"0 из {w}"))
            continue
        ok += 1
        got_w += w
        detail, t = "", None
        if i.get("kind") == "pair":
            answered = [p for p in call.get("pairs") or [] if p.get("a")]
            detail = f"вопросов клиента с ответом: {len(answered)}" if answered else "содержательных вопросов не было"
        else:
            refs = [k for k in (checks.get(i["id"]) or {}).get("refs", []) if k in by]
            if refs:
                q = by[refs[0]]["text"]
                q = q if len(q) <= 110 else q[:110].rsplit(" ", 1)[0] + "…"
                detail, t = f"«{html_escape(q)}»", by[refs[0]].get("start")
        if fs:
            detail = "замечание снято руководителем" + (" · " + detail if detail else "")
        rows.append(("ok", "Выполнено", i["title"], detail, t, f"{w} из {w}"))
    crit_any = any(f["severity"] == "critical" for f in storage.active_findings(call))
    raw = 10 * got_w / total_w if total_w else 10.0
    with st.expander(f"Чек-лист звонка: выполнено {ok} из {n_app} применимых пунктов · оценка {call.get('score', '—')}/10",
                     expanded=False):
        with st.container(key="cklist"):
            hdr = st.columns([1.3, 1.2, 7, 1.1])
            for col, t_ in zip(hdr, ["Статус", "Момент", "Пункт чек-листа", "Баллы"]):
                col.caption(t_)
            for n_, (kind, pill, title, detail, t, wt) in enumerate(rows):
                col = st.columns([1.3, 1.2, 7, 1.1], vertical_alignment="top")
                col[0].markdown(f'<span class="ck-pill ck-{kind}">{pill}</span>', unsafe_allow_html=True)
                if t is not None and call.get("audio"):
                    col[1].button(mmss(t), key=f"ck_t_{n_}", type="tertiary", icon=":material/schedule:",
                                  on_click=goto, args=("Разбор звонка", call["id"], t), help="Перемотать запись к этому моменту")
                col[2].markdown(f'<div class="ck-{kind}"><span class="ck-t">{html_escape(title)}</span>'
                                + (f'<div class="ck-d">{detail}</div>' if detail else "") + "</div>", unsafe_allow_html=True)
                col[3].markdown(f'<span class="ck-w ck-{kind}">{wt}</span>', unsafe_allow_html=True)
        st.caption(f"Оценка: {got_w} из {total_w} баллов → {got_w}/{total_w} × 10 = {raw:.1f}"
                   + (f"; есть критичное замечание — не выше 3,0 → **{call.get('score')}**" if crit_any and raw > 3.0 else "")
                   + ". Критичный пункт весит 2 балла, некритичный — 1; «не применимо» не учитывается.")


def on_note() -> None:
    """Заметка руководителя из строки под волной (плеер кладёт JSON в скрытое поле note_bridge)."""
    import json as _json

    raw = st.session_state.get("note_bridge") or ""
    st.session_state["note_bridge"] = ""
    try:
        d = _json.loads(raw)
    except ValueError:
        return
    if not d.get("call") or not str(d.get("text") or "").strip() or storage.load_call(d["call"]) is None:
        return
    storage.add_note(d["call"], float(d.get("t") or 0), d["text"])
    st.session_state.update(call_id=d["call"], seek=float(d.get("t") or 0), nonce=st.session_state.get("nonce", 0) + 1)
    st.toast(f"Заметка на {mmss(float(d.get('t') or 0))} сохранена и попадёт в карточку оператора")


def current_call() -> dict | None:
    if not calls_all:
        st.info("Звонков пока нет.")
        return None
    ids = {c["id"] for c in calls_all}
    cid = st.session_state.get("call_id")
    if cid not in ids:
        order = sorted(calls_all, key=lambda c: ({"red": 0, "yellow": 1, "green": 2}[c["color"]], c["id"]))
        cid = order[0]["id"]
        st.session_state["call_id"] = cid
    return storage.load_call(cid)


def screen_call() -> None:
    st.title("Разбор звонка")
    call = current_call()
    if not call:
        return
    act = storage.active_findings(call)
    team = teamdir.load()
    queue = [c for c in sorted(calls_all, key=lambda c: ({"red": 0, "yellow": 1, "green": 2}[c["color"]], c["id"]))
             if c["id"] != call["id"] and c["color"] != "green" and any(f["status"] == "pending" for f in c["findings"])]
    nav = st.columns([3, 4, 2], vertical_alignment="center")
    nav[0].button(f"← {NAME(call['employee'])}: все звонки", type="tertiary", on_click=goto_emp, args=(call["employee"],))
    if queue:
        nav[1].button(f"Следующий звонок, где ждут решения →  ·  в очереди {len(queue)}", on_click=goto,
                      args=("Разбор звонка", queue[0]["id"]),
                      help=f"{STATUS_TXT[queue[0]['color']]} · {LABEL(queue[0], True)}")
    with nav[2].popover("Удалить звонок"):
        st.markdown(f"Удалить звонок **{LABEL(call, True)}** из кабинета?")
        st.caption("Разбор и запись переносятся в архив `data/archive/deleted/` — их можно вернуть. "
                   "Решения руководителя по этому звонку остаются в журнале.")
        st.button("Да, удалить", type="primary", key=f"del_{call['id']}", on_click=delete_call, args=(call["id"],))
    eid = teamdir.emp_id(call["employee"], team)
    crit = sum(f["severity"] == "critical" for f in act)
    st.markdown(
        f'<div class="crm"><div><span class="sbadge {call["color"]}">{STATUS_TXT[call["color"]]}</span></div>'
        f'<div class="grow"><span class="k">Оператор</span><span class="v">{html_escape(NAME(call["employee"]))}'
        + (f'<span class="id">ID: {eid}</span>' if eid else "") + "</span></div>"
        f'<div><span class="k">Звонок</span><span class="v">{html_escape(teamdir.call_when(call, team))} · {mmss(call.get("duration"))}</span></div>'
        f'<div><span class="k">Оценка</span><span class="v">{call.get("score", "—")}/10'
        + (f' <span style="font-size:13px;color:#c62f34;font-weight:600">· критичных {crit}</span>' if crit else "")
        + "</span></div></div>", unsafe_allow_html=True)
    st.text_input("note_bridge", key="note_bridge", on_change=on_note, label_visibility="collapsed")
    warn = call_warnings(call)  # технические детали — только если что-то пошло не так и стоит перепроверить
    if warn:
        st.markdown(warn)
    if call.get("summary"):
        st.info("  \n".join(call["summary"]))
    checklist_block(call)
    for fl in call.get("flags", []):
        st.warning(f"{fl['title']}" + (f": {fl['why']}" if fl.get("why") else ""))

    left, right = st.columns([5, 4], gap="medium")
    with left:
        missing = bool(call.get("audio")) and not (storage.DATA_DIR / call["audio"]).exists()
        if missing:
            st.warning("Файл записи не найден в data/ — разбор доступен, прослушивание нет. Положите запись в "
                       f"`data/{call['audio']}` или перезапустите приложение (демо-записи подкладываются автоматически).")
        if call.get("audio") and not missing:
            audio = compact_audio(storage.DATA_DIR / call["audio"])
            H = 860  # волна + расшифровка; правая колонка с замечаниями обычно не короче
            untimed = sum(f.get("t_start") is None and f["status"] != "rejected" for f in call["findings"])
            html = build_player_html(audio, "audio/mpeg", call["turns"], player_findings(call["findings"]), height=H,
                                     seek_to=st.session_state.get("seek"), nonce=st.session_state.get("nonce", 0),
                                     untimed=untimed, notes=call.get("notes"), call_id=call["id"])
            st.iframe(html, height=H + 4)
        else:
            st.caption("Текстовый звонок (без аудио)")
            marks = {k: f for f in act for k in f["turns"]}
            for t in call["turns"]:
                line = f"**[{t['idx']}] {'Специалист' if t['role'] == 'operator' else 'Клиент'}:** {t['text']}"
                if t["idx"] in marks:
                    color = "red" if marks[t["idx"]]["severity"] == "critical" else "orange"
                    line = f":{color}-background[{line}]"
                st.markdown(line)
        no_time = [f for f in call["findings"] if f.get("t_start") is None and f["status"] != "rejected"]
        if no_time and call.get("audio"):
            st.caption("Не сделано за весь звонок (без момента на записи): "
                       + ", ".join(f"**{f['title']}**" for f in no_time))
        fixed = [t for t in call["turns"] if t.get("raw")]
        if fixed:
            with st.expander(f"Фраза в расшифровке выглядит странно? Исходный вариант распознавания ({len(fixed)})"):
                st.caption("Агент исправляет явные ошибки распознавания: термины SkyNet, слова не из словаря (сверка со "
                           "вторым движком), название улицы по реплике специалиста. Здесь — что было до исправления.")
                for t in fixed:
                    st.markdown(f"{mmss(t.get('start'))} · ~~{t['raw'][:160]}~~  \n→ {t['text'][:160]}")
    with right.container(height=880, border=False):  # замечания прокручиваются внутри, страница не растягивается
        st.markdown(f"#### Замечания агента · {len(act)}")
        if not act:
            st.success("Замечаний нет — звонок по скрипту.")
        show_rej = st.toggle("Показывать снятые", value=False)
        for f in call["findings"]:
            if f["status"] == "rejected" and not show_rej:
                continue
            finding_card(call, f)
        with st.expander("Добавить своё замечание (агент пропустил)"):
            turn = st.selectbox("Реплика", [t["idx"] for t in call["turns"]],
                                format_func=lambda k: f"[{k}] {next(t for t in call['turns'] if t['idx'] == k)['text'][:70]}")
            crit = st.selectbox("Критерий", [i["id"] for i in cl_for(call)["items"] if i.get("kind") != "flag"],
                                format_func=lambda c: TITLES[c])
            sev = st.radio("Критичность", ["critical", "minor"], horizontal=True,
                           format_func=lambda s: "критично" if s == "critical" else "некритично")
            comment = st.text_input("Что не так")
            if st.button("Добавить замечание", disabled=not comment):
                c = storage.add_manager_finding(call["id"], turn, crit, TITLES[crit], sev, comment, cl_for(call))
                st.toast(f"Замечание добавлено (учтено как пропуск агента). Звонок: {STATUS_TXT[c['color']]}, оценка {c['score']}")
                st.rerun()
        notes = call.get("notes") or []
        if notes:
            st.markdown(f"#### Заметки руководителя · {len(notes)}")
            for n in sorted(notes, key=lambda n: n["t"]):
                with st.container(border=True):
                    row = st.columns([1, 3], vertical_alignment="center")
                    row[0].button(mmss(n['t']), icon=":material/schedule:", key=f"note_seek_{n['id']}", on_click=goto,
                                  args=("Разбор звонка", call["id"], n["t"]), width="stretch")
                    row[1].markdown(n["text"])



# ---------- 3. Карточка оператора ----------
def operator_card_md(call: dict) -> str:
    conf = [f for f in call["findings"] if f["status"] in ("confirmed", "edited")]
    better = {a["finding_id"]: a["better_phrase"] for a in (call.get("coaching") or {}).get("action_items", [])}
    by = {t["idx"]: t for t in call["turns"]}
    lines = [f"# Обратная связь: {NAME(call['employee'])}", f"Звонок {LABEL(call)} · оценка {call.get('score', '—')}/10", ""]
    good = [good_line(call, g) for g in (call.get("coaching") or {}).get("good_points") or []]
    if good:
        lines += ["## Что получилось хорошо", *[f"- {g}" for g in good], ""]
    lines += ["## Что разобрать"]
    if not conf:
        lines.append("- Подтверждённых замечаний нет.")
    for f in conf:
        comp = competency(call, f["criterion"])
        lines.append(f"### {f['title']} ({'критично' if f['severity'] == 'critical' else 'некритично'})"
                     + (f" — {mmss(f['t_start'])}" if f.get("t_start") is not None else "")
                     + (f" · бланк SkyNet: {comp}" if comp else ""))
        for k in f.get("turns", []):
            if k in by:
                lines.append(f"> {'Вы' if by[k]['role'] == 'operator' else 'Клиент'}: {by[k]['text']}")
        lines.append(f"\n**Что упущено:** {f['why']}")
        if f.get("comment"):
            lines.append(f"**Комментарий руководителя:** {f['comment']}")
        if better.get(f["id"]):
            lines.append(f"**Как сказать лучше:** {better[f['id']]}")
        lines.append("")
    notes = sorted(call.get("notes") or [], key=lambda n: n["t"])
    if notes:
        lines += ["## Работа над ошибками: заметки руководителя", ""]
        for n in notes:
            near = min(call["turns"], key=lambda t: abs((t.get("start") or 0) - n["t"]), default=None)
            lines.append(f"- **{mmss(n['t'])}** — {n['text']}")
            if near:
                lines.append(f"  > {'Вы' if near['role'] == 'operator' else 'Клиент'}: {near['text'][:200]}")
        lines.append("")
    return "\n".join(lines)


def good_line(call: dict, g) -> str:
    """«[7] текст» / «7: текст» -> «01:12 — текст» (специалисту понятен момент записи, а не номер реплики)."""
    import re
    text = good_point_text(g)
    m = re.match(r"\s*\[?(\d+)\]?\s*[:.)\]]?\s*(.+)", text)
    if not m:
        return text
    t = next((x for x in call["turns"] if x["idx"] == int(m.group(1))), None)
    return f"{mmss(t['start'])} — {m.group(2)}" if t and t.get("start") is not None else m.group(2)


def screen_card() -> None:
    st.title("Карточка оператора")
    st.caption("Обратная связь специалисту: только замечания, которые руководитель подтвердил или уточнил. Снятые не попадают.")
    call = pick_call("pick_card")
    if not call:
        return
    pending = [f for f in call["findings"] if f["status"] == "pending"]
    if pending:
        cols = st.columns([5, 2])
        cols[0].warning(f"{len(pending)} {plural(len(pending), 'замечание ждёт', 'замечания ждут', 'замечаний ждут')} решения "
                        "руководителя — в карточку пока не попадут: "
                        + ", ".join(f"**{f['title']}**" for f in pending))
        cols[1].button("Перейти к разбору →", on_click=goto, args=("Разбор звонка", call["id"]), width="stretch")
    conf = [f for f in call["findings"] if f["status"] in ("confirmed", "edited")]
    for n in sorted(call.get("notes") or [], key=lambda n: n["t"]):
        if call.get("audio"):
            st.button(f"Послушать заметку с {mmss(n['t'])}", key=f"card_note_{n['id']}",
                      on_click=goto, args=("Разбор звонка", call["id"], n["t"]))
    for f in conf:
        if f.get("t_start") is not None and call.get("audio"):
            st.button(f"Послушать «{f['title']}» с {mmss(f['t_start'])}", key=f"card_seek_{f['id']}",
                      on_click=goto, args=("Разбор звонка", call["id"], f["t_start"]))
    md = operator_card_md(call)
    with st.container(border=True):
        st.markdown(md)
    st.download_button("Скачать карточку (.md)", md, file_name=f"feedback_{call['id'].replace('/', '_')}.md",
                       mime="text/markdown")


# ---------- 4. Паспорт доверия ----------
def pct(x: float | None) -> str:
    return "—" if x is None else f"{x:.0%}"


def release_quality() -> dict | None:
    import json
    p = ROOT / "data" / "quality_release.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def screen_trust() -> None:
    st.title("Паспорт доверия ИИ")
    st.caption("Насколько замечаниям агента можно доверять — по каждому пункту чек-листа. "
               "До пилота — на эталонной разметке, в работе — по вашим решениям «Верно / Снять».")
    q = release_quality()
    if q:
        st.subheader("До пилота: проверка на эталонных диалогах")
        m = st.columns(3)
        m[0].metric("Цены: критичные замечания верны", pct(q["price_verified"]["precision"]),
                    help=f"Критичное по цене ставится, только если код сверил сумму со справочником skynet.ru. "
                         f"Нашёл {pct(q['price_verified']['recall'])} ошибок в ценах.")
        m[1].metric("Вопрос клиента без ответа: найдено", pct(q["pairs"]["problem_recall"]),
                    help=f"Из них верных: {pct(q['pairs']['problem_precision'])}")
        m[2].metric("Общее качество (F1)", f"{q['macro_f1']:.2f}",
                    help=f"Среднее по пунктам чек-листа, 95% ДИ {q['macro_f1_ci'][0]}–{q['macro_f1_ci'][1]}; {q['dataset']}")
        rows = []
        for iid, v in q["items"].items():
            if not v["support"]:
                continue
            trust_word = "высокое" if v["precision"] >= 0.85 and v["recall"] >= 0.8 else "среднее" if v["f1"] >= 0.7 else "низкое — проверяйте"
            rows.append({"Пункт": TITLES.get(iid, iid), "Замечание верно": pct(v["precision"]),
                         "Нарушений найдено": pct(v["recall"]), "Нарушений в эталоне": v["support"], "Доверие": trust_word})
        rows.sort(key=lambda r: ("высокое", "среднее", "низкое — проверяйте").index(r["Доверие"]))
        st.dataframe(rows, hide_index=True, width="stretch", height=36 * (len(rows) + 1) + 4)
        st.caption(f"«Замечание верно» — когда агент отметил нарушение, как часто он прав; «нарушений найдено» — какую долю "
                   f"настоящих нарушений он отметил. Релиз {q['release']}, {q['runs']} прогона на {q['dataset']}.")
        qa = q["items"].get("question_answered")
        if qa and qa["f1"] < 0.8:
            st.info(f"**Почему «Ответы на вопросы клиента» ниже остальных ({pct(qa['f1'])}).** Это единственный пункт, где "
                    "модель должна понять смысл: ответил ли специалист по существу или ушёл в сторону. Остальные пункты код "
                    f"проверяет по фактам. В эталоне всего {qa['support']} таких нарушений — одна ошибка сдвигает метрику на "
                    "~14 пунктов. Вопросы о деньгах проверяет код (в ответе должна быть сумма). Руководитель видит вопрос и "
                    "ответ рядом на волне — ложную тревогу снимает за секунды. **На Claude Sonnet 5.5 тот же пункт — 0,88, "
                    "найдено 100%** (`LLM_PROFILE=claude`).")
    st.subheader("В работе: по вашим решениям")
    stats = storage.get_calibration_stats()
    if not stats:
        st.info("Решений пока нет. Нажимайте «Подтвердить» или «Снять» на экране «Разбор звонка» — здесь появится точность "
                "агента на ваших звонках.")
    else:
        rows = [{"Пункт": TITLES.get(c, c), "Подтверждено": s["confirmed"], "Уточнено": s["edited"],
                 "Снято": s["rejected"], "Пропущено агентом": s["missed_by_agent"],
                 "Замечание верно": pct(s["precision"]), "Нарушений найдено (оценка)": pct(s["recall_est"])}
                for c, s in sorted(stats.items(), key=lambda kv: TITLES.get(kv[0], kv[0]))]
        st.dataframe(rows, hide_index=True, width="stretch")
        total_ok = sum(s["confirmed"] + s["edited"] for s in stats.values())
        total_rej = sum(s["rejected"] for s in stats.values())
        if total_ok + total_rej:
            st.metric("Замечаний агента подтверждено", pct(total_ok / (total_ok + total_rej)),
                      help="(подтверждено + уточнено) / (подтверждено + уточнено + снято)")
        prec = [(c, p) for c, s in stats.items() for p in s["precedents"]]
        if prec:
            with st.expander(f"Снятые замечания ({len(prec)})"):
                for c, p in prec:
                    st.markdown(f"- **{TITLES.get(c, c)}** — {' / '.join(p['turn_texts'])[:200]}  \n"
                                f"  агент: «{p['original_why']}» → руководитель: «{p['manager_comment'] or 'снял без комментария'}»")
    st.subheader("Остаётся за руководителем (не видно по аудиозаписи)")
    st.markdown("- **Грамотная речь:** ударения, интонация, «улыбка в голосе», громкость — агент видит только текст расшифровки.\n"
                "- **Стрессоустойчивость:** лицо, тело, реакция после звонка — агент видит лишь проявления в словах (грубость, давление).\n"
                "- **Аналитическое мышление:** глубина разбора ситуации специалистом — по одному звонку не оценивается.")


# ---------- 5. Загрузка ----------
NEW = "Новый сотрудник…"


@st.cache_resource
def upload_jobs() -> dict:
    """Очередь разбора на сервере: переживает переключение вкладок и перезагрузку страницы (живёт, пока жив процесс)."""
    import threading
    return {"lock": threading.Lock(), "items": [], "thread": None}


def _run_jobs(jobs: dict) -> None:
    from scripts.process_calls import process_one

    while True:
        with jobs["lock"]:
            job = next((j for j in jobs["items"] if j["status"] == "queued"), None)
            if job is None:
                jobs["thread"] = None
                return
            job["status"] = "running"
        try:
            call = process_one(Path(job["path"]), job["emp"], CL, DEFAULT_CL, coaching=True)
            storage.save_call(call)
            job.update(status="done", call_id=call["id"], color=call["color"], score=call["score"])
        except Exception as e:  # noqa: BLE001 — руководителю нужна понятная причина, а не трассировка
            job.update(status="error", error=friendly_error(e))


def screen_upload() -> None:
    import threading

    st.title("Загрузить звонки")
    st.caption("Записи (MP3, WAV, M4A, OGG) или текст «Оператор: … / Клиент: …». Разбор идёт на сервере в фоне: можно "
               "переключаться между вкладками — готовый звонок появится в кабинете.")
    people = sorted((e for e in TEAM["employees"] if e != "mentor"), key=lambda e: TEAM["employees"][e])
    opts = people + [NEW] + (["mentor"] if "mentor" in TEAM["employees"] else [])
    pick = st.selectbox("Сотрудник", opts, format_func=lambda e: e if e == NEW else TEAM["employees"][e])
    new_name = st.text_input("Фамилия и имя", placeholder="например, Петров Иван") if pick == NEW else ""
    files = st.file_uploader("Записи звонков", type=["mp3", "wav", "m4a", "ogg", "txt", "json"], accept_multiple_files=True)
    ready = files and (pick != NEW or new_name.strip())
    jobs = upload_jobs()
    if st.button("Разобрать", type="primary", disabled=not ready):
        slug = teamdir.add_employee(new_name) if pick == NEW else pick
        inbox = storage.DATA_DIR / "inbox" / slug
        inbox.mkdir(parents=True, exist_ok=True)
        with jobs["lock"]:
            for f in files:
                p = inbox / f.name
                p.write_bytes(f.getvalue())  # файл сохранён до разбора — не потеряется при уходе со страницы
                jobs["items"].append({"file": f.name, "emp": slug, "path": str(p), "status": "queued"})
            if jobs["thread"] is None:
                jobs["thread"] = threading.Thread(target=_run_jobs, args=(jobs,), daemon=True)
                jobs["thread"].start()
        st.toast(f"В очереди: {len(files)}. Можно переходить на другие вкладки.")

    def open_from_queue(call_id: str) -> None:
        goto("Разбор звонка", call_id)
        st.session_state["_full_rerun"] = True  # кнопка внутри фрагмента перерисовывает только фрагмент

    @st.fragment(run_every=3)
    def progress() -> None:
        if st.session_state.pop("_full_rerun", False):
            st.rerun(scope="app")
        items = list(jobs["items"])
        if not items:
            return
        st.subheader("Очередь разбора")
        label = {"queued": "в очереди", "running": "распознавание и разбор…", "done": "готово", "error": "ошибка"}
        for k, j in enumerate(reversed(items[-20:])):
            row = st.columns([6, 2], vertical_alignment="center")
            if j["status"] == "done":
                row[0].markdown(f"{dot(j['color'])}**{html_escape(j['file'])}** · {NAME(j['emp'])} · "
                                f"{STATUS_TXT[j['color']]}, оценка {j['score']}/10", unsafe_allow_html=True)
                row[1].button("Открыть разбор", key=f"up_{k}_{j['call_id']}", on_click=open_from_queue, args=(j["call_id"],))
            elif j["status"] == "error":
                row[0].markdown(f":red[**{j['file']}** · {j.get('error', '')}]")
            else:
                row[0].markdown(f"**{j['file']}** · {NAME(j['emp'])} · :gray[{label[j['status']]}]")
    progress()


def friendly_error(e: Exception) -> str:
    name, text = type(e).__name__, str(e)
    if "APIConnectionError" in name or "Connection" in text or "refused" in text.lower():
        return ("языковая модель недоступна. Проверьте, что Ollama запущена (ollama serve) и адрес LLM_BASE_URL "
                "(в Docker — DOCKER_LLM_BASE_URL) указан верно")
    if "ffmpeg" in text.lower() or "Invalid data" in text or "decode" in text.lower():
        return "не удалось прочитать аудио — проверьте, что файл не повреждён"
    if "APITimeout" in name or "timed out" in text.lower():
        return "модель не ответила вовремя — повторите позже"
    return f"ошибка разбора ({name}: {text[:120]})"


{"Команда": screen_team, "Сотрудник": screen_emp, "Разбор звонка": screen_call, "Карточка оператора": screen_card,
 "Паспорт доверия": screen_trust, "Загрузить звонки": screen_upload}[st.session_state["screen"]]()
