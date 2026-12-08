"""Shared light theme, clean pure-navigation sidebar, and reusable UI cards."""
import json
import streamlit as st

THEME_CSS = """
    <style>
    :root {
        --ink: #111827;
        --ink-2: #374151;
        --muted: #6B7280;
        --line: #E5E7EB;
        --line-soft: #F1F2F5;
        --surface: #FFFFFF;
        --canvas: #F6F7FB;
        --brand: #EA580C;
        --brand-soft: #FFF1E7;
        --route: #2563EB;
        --good: #15803D;
        --good-soft: #DCFCE7;
        --bad: #B91C1C;
        --bad-soft: #FEE2E2;
        --warn-soft: #FEF3C7;
    }
    .block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1220px; }
    header[data-testid="stHeader"] { background: transparent; }
    section[data-testid="stSidebar"] { border-right: 1px solid var(--line); }
    section[data-testid="stSidebar"] .block-container { padding-top: 1.4rem; }

    /* ---------- Sidebar (Pure navigation only) ---------- */
    .brand { display:flex; align-items:center; gap:10px; margin-bottom: 1rem; }
    .brand-logo {
        width: 36px; height: 36px; border-radius: 10px; background: var(--brand);
        display:flex; align-items:center; justify-content:center; font-size: 19px;
    }
    .brand-name { font-weight: 800; font-size: 1.02rem; color: var(--ink); line-height: 1.15; }
    .brand-sub { font-size: 0.75rem; color: var(--muted); }
    .nav-label {
        font-size: 0.69rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
        color: var(--muted); margin: 0.4rem 0 0.5rem;
    }
    section[data-testid="stSidebar"] [data-testid="stPageLink"] a {
        border: 1px solid transparent; border-radius: 10px; padding: 9px 11px; margin-bottom: 4px;
        background: transparent; display: flex; align-items: center; min-height: 42px;
        width: 100%; box-sizing: border-box; font-weight: 600;
    }
    section[data-testid="stSidebar"] [data-testid="stPageLink"] a:hover {
        background: #F3F4F6; border-color: var(--line);
    }
    .nav-current {
        border: 1.5px solid #FDBA74; background: var(--brand-soft); border-radius: 10px;
        padding: 9px 11px; margin-bottom: 6px;
    }
    .nav-current-title {
        display:flex; align-items:center; gap: 7px; font-weight: 700; font-size: 0.92rem; color: var(--ink);
    }
    .nav-desc { font-size: 0.76rem; color: var(--ink-2); margin-top: 2px; }

    /* ---------- Clean underline tabs (no heavy button boxes) ---------- */
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px; background: transparent; padding: 0; border-radius: 0;
        border: none; border-bottom: 1.5px solid var(--line); width: 100%;
    }
    .stTabs [data-baseweb="tab"] {
        height: 42px; padding: 0 2px; border-radius: 0; background: transparent;
    }
    .stTabs [data-baseweb="tab"] p { font-weight: 600; font-size: 0.95rem; color: var(--muted); }
    .stTabs [aria-selected="true"] p { color: var(--brand); font-weight: 750; }
    .stTabs [data-baseweb="tab-highlight"] { background-color: var(--brand); height: 2.5px; }
    .stTabs [data-baseweb="tab-border"] { display: none; }

    /* ---------- Hero ---------- */
    .hero h1 {
        font-size: 1.95rem; font-weight: 800; letter-spacing: -0.02em; color: var(--ink);
        margin: 0; padding: 0; line-height: 1.15;
    }
    .hero p { color: var(--muted); font-size: 0.98rem; margin: 0.3rem 0 0; max-width: 740px; }
    .eyebrow {
        font-size: 0.71rem; font-weight: 700; letter-spacing: 0.09em; text-transform: uppercase;
        color: var(--brand); margin-bottom: 0.25rem;
    }

    /* ---------- Cards ---------- */
    .story-grid {
        display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
        gap: 14px; margin: 0.9rem 0 1.3rem;
    }
    .story-card {
        background: var(--surface); border: 1px solid var(--line); border-radius: 14px;
        padding: 18px; box-shadow: 0 1px 2px rgba(17,24,39,0.03);
    }
    .story-icon { font-size: 1.55rem; margin-bottom: 8px; }
    .story-title { font-weight: 750; font-size: 0.98rem; color: var(--ink); margin-bottom: 5px; }
    .story-text { font-size: 0.87rem; color: var(--ink-2); line-height: 1.5; }

    .guide-grid {
        display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 12px; margin: 0.6rem 0 1rem;
    }
    .guide-card {
        background: var(--surface); border: 1px solid var(--line); border-radius: 12px;
        padding: 13px 15px;
    }
    .guide-card.pick { border-color: #FDBA74; background: #FFFBF7; }
    .guide-head { display:flex; align-items:center; justify-content:space-between; gap:6px; margin-bottom:4px; }
    .guide-name { font-weight: 750; font-size: 0.93rem; color: var(--ink); }
    .guide-badge {
        font-size: 0.66rem; font-weight: 700; padding: 2px 7px; border-radius: 999px;
        background: var(--brand-soft); color: var(--brand); white-space: nowrap;
    }
    .guide-text { font-size: 0.82rem; color: var(--ink-2); line-height: 1.45; }

    .kpi-grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 1rem; }
    .kpi {
        background: var(--surface); border: 1px solid var(--line); border-radius: 14px;
        padding: 15px 17px; box-shadow: 0 1px 2px rgba(17,24,39,0.03);
    }
    .kpi-label { font-size: 0.81rem; color: var(--muted); font-weight: 600; display:flex; align-items:center; gap:6px; }
    .kpi-value { font-size: 1.65rem; font-weight: 800; color: var(--ink); margin-top: 5px; letter-spacing: -0.01em; }
    .kpi-sub { font-size: 0.8rem; margin-top: 4px; color: var(--muted); }
    .kpi-sub.good { color: var(--good); font-weight: 600; }
    .kpi-sub.bad { color: var(--bad); font-weight: 600; }

    .panel {
        background: var(--surface); border: 1px solid var(--line); border-radius: 14px;
        padding: 18px 18px 10px;
    }
    .panel-title { font-weight: 750; font-size: 0.98rem; color: var(--ink); margin-bottom: 2px; }
    .panel-sub { font-size: 0.79rem; color: var(--muted); margin-bottom: 12px; }
    .note {
        display:flex; gap:10px; align-items:flex-start; border-radius: 12px; padding: 10px 14px;
        font-size: 0.85rem; line-height: 1.45; color: var(--ink-2); margin: 0 0 12px;
        background: #EFF6FF; border: 1px solid #BFDBFE;
    }
    .note.warm { background: var(--brand-soft); border-color: #FED7AA; }
    .note b { color: var(--ink); }
    .note-icon { font-size: 1rem; line-height: 1.3; }
    .real-sim { display:flex; flex-wrap:wrap; gap: 6px 16px; font-size: 0.79rem; color: var(--muted); margin: 8px 2px 0; }
    .real-sim .tag { font-weight: 700; padding: 1px 8px; border-radius: 999px; margin-right: 4px; font-size: 0.71rem; }
    .real-sim .tag.real { background: var(--good-soft); color: var(--good); }
    .real-sim .tag.sim { background: var(--warn-soft); color: #92400E; }

    .stops { position: relative; margin: 6px 0 10px; }
    .stop { display:flex; gap: 12px; position: relative; padding-bottom: 16px; }
    .stop:not(:last-child)::before {
        content: ""; position: absolute; left: 15px; top: 32px; bottom: 0; width: 2px; background: var(--line);
    }
    .stop-icon {
        flex: 0 0 32px; height: 32px; border-radius: 50%; display:flex; align-items:center; justify-content:center;
        font-size: 15px; background: var(--line-soft); border: 1px solid var(--line);
    }
    .stop-icon.rider { background: #FFEDD5; border-color: #FED7AA; }
    .stop-icon.store { background: #DCFCE7; border-color: #BBF7D0; }
    .stop-icon.home { background: #DBEAFE; border-color: #BFDBFE; }
    .stop-body { flex: 1; min-width: 0; }
    .stop-row { display:flex; justify-content: space-between; align-items: baseline; gap: 8px; }
    .stop-title { font-weight: 650; font-size: 0.9rem; color: var(--ink); }
    .stop-time { font-weight: 700; font-size: 0.85rem; color: var(--ink-2); white-space: nowrap; font-variant-numeric: tabular-nums; }
    .stop-meta { font-size: 0.78rem; color: var(--muted); margin-top: 2px; }
    .pill { display:inline-block; font-size: 0.71rem; font-weight: 700; padding: 1px 8px; border-radius: 999px; margin-left: 6px; }
    .pill.good { background: var(--good-soft); color: var(--good); }
    .pill.bad { background: var(--bad-soft); color: var(--bad); }

    .facts { border-top: 1px solid var(--line-soft); margin-top: 4px; padding-top: 8px; }
    .fact { display:flex; justify-content: space-between; padding: 6px 0; font-size: 0.84rem; border-bottom: 1px solid var(--line-soft); gap: 10px; }
    .fact:last-child { border-bottom: none; }
    .fact span:first-child { color: var(--muted); }
    .fact span:last-child { color: var(--ink); font-weight: 600; text-align: right; }

    .section-title { font-size: 1.15rem; font-weight: 750; color: var(--ink); margin: 0.5rem 0 0.15rem; }
    .section-sub { font-size: 0.88rem; color: var(--muted); margin-bottom: 0.85rem; }

    .answer {
        background: var(--surface); border: 1px solid var(--line); border-left: 5px solid var(--good);
        border-radius: 14px; padding: 14px 18px; margin: 0.4rem 0 1rem;
        box-shadow: 0 1px 2px rgba(17,24,39,0.03);
    }
    .answer-label {
        font-size: 0.7rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: var(--good);
    }
    .answer-title { font-size: 1.18rem; font-weight: 800; color: var(--ink); margin: 2px 0 4px; }
    .answer-text { font-size: 0.89rem; color: var(--ink-2); line-height: 1.5; }

    .learn-steps { display:grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 10px; margin: 0.6rem 0 1rem; }
    .learn-step {
        background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: 12px 14px;
        font-size: 0.84rem; color: var(--ink-2); line-height: 1.45;
    }
    .learn-step b { display:block; color: var(--ink); font-size: 0.91rem; margin-bottom: 3px; }

    div[data-testid="stExpander"] details { background: var(--surface); border-radius: 12px; }
    .main iframe, section.stMain iframe { border-radius: 14px; border: 1px solid var(--line) !important; }

    /* ---------- Minimalist wizard progress bar (zero buttons) ---------- */
    .wiz-bar {
        display: flex; align-items: center; gap: 0; margin: 0.7rem 0 1.15rem;
        padding: 11px 16px; background: var(--surface); border: 1px solid var(--line);
        border-radius: 14px; box-shadow: 0 1px 2px rgba(17,24,39,0.03);
    }
    .wiz-step { display: flex; align-items: center; gap: 9px; white-space: nowrap; }
    .wiz-num {
        width: 26px; height: 26px; border-radius: 50%; display: inline-flex;
        align-items: center; justify-content: center; font-size: 0.78rem; font-weight: 800;
        background: #F3F4F6; color: var(--muted); border: 1.5px solid var(--line); flex-shrink: 0;
    }
    .wiz-step.active .wiz-num { background: var(--brand); color: #fff; border-color: var(--brand); }
    .wiz-step.done .wiz-num { background: var(--good); color: #fff; border-color: var(--good); }
    .wiz-lbl { font-size: 0.88rem; font-weight: 600; color: var(--muted); }
    .wiz-step.active .wiz-lbl { color: var(--ink); font-weight: 750; }
    .wiz-step.done .wiz-lbl { color: var(--ink-2); }
    .wiz-line { flex: 1; height: 2px; background: var(--line); margin: 0 14px; border-radius: 2px; }
    .wiz-line.done { background: #86EFAC; }
    .trip-chip {
        display: flex; align-items: stretch; flex-wrap: nowrap;
        background: var(--surface); border: 1px solid var(--line); border-radius: 12px;
        padding: 12px 0; box-sizing: border-box; min-width: 0;
    }
    /* Trip column hugs its text; the other columns share the leftover space equally
       (and never truncate - the trip name gets the ellipsis first on narrow screens). */
    .tc-seg { padding: 0 16px; min-width: 0; }
    .tc-seg:first-child { flex: 0 1 auto; }
    .tc-seg + .tc-seg { flex: 1 1 0; min-width: max-content; border-left: 1px solid var(--line); }
    .tc-lbl {
        font-size: 0.68rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
        color: var(--muted); margin-bottom: 3px;
    }
    .tc-val {
        font-size: 0.92rem; font-weight: 700; color: var(--ink);
        white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }
    .tc-detail { font-weight: 500; color: var(--muted); }
    /* Phones: the trip name gets its own full-width row; Agent and View share the row below. */
    @media (max-width: 640px) {
        .trip-chip { flex-wrap: wrap; row-gap: 10px; }
        .tc-seg:first-child {
            flex: 1 0 100%; padding-bottom: 10px; border-bottom: 1px solid var(--line);
        }
        .tc-seg:nth-child(2) { border-left: none; }
        .tc-seg + .tc-seg { min-width: 0; }
    }
    /* "Change trip" button: same height and corners as the trip chip beside it */
    div[data-testid="stHorizontalBlock"]:has(.trip-chip) { align-items: stretch; }
    div[data-testid="stHorizontalBlock"]:has(.trip-chip) [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
    div[data-testid="stHorizontalBlock"]:has(.trip-chip) > div[data-testid="stColumn"] > div,
    div[data-testid="stHorizontalBlock"]:has(.trip-chip) [data-testid="stElementContainer"]:has([data-testid="stButton"]),
    div[data-testid="stHorizontalBlock"]:has(.trip-chip) [data-testid="stButton"] { height: 100%; }
    div[data-testid="stHorizontalBlock"]:has(.trip-chip) [data-testid="stButton"] button {
        height: 100%; padding: 12px 16px; border-radius: 12px;
    }

    /* ---------- Alerts: same padding/corners as cards, stronger tints ---------- */
    div[data-testid="stAlertContainer"] {
        padding: 12px 16px; border-radius: 12px; border: 1px solid transparent;
    }
    div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {
        background: var(--good-soft); border-color: #86EFAC; color: #14532D;
    }
    div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {
        background: var(--warn-soft); border-color: #FCD34D; color: #78350F;
    }
    div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) *,
    div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) * { color: inherit; }
    </style>
"""

NAV_GROUPS = (
    ("Interactive Demo", (
        ("app.py", "One delivery", "🛵", "1 restaurant → 1 customer"),
        ("pages/2_Multi_Order_D3QN.py", "Several deliveries", "📦", "1 rider serving 1–3 customers"),
    )),
    ("Technical & Research", (
        ("pages/3_Data_and_Experiments.py", "Data & experiments", "🔬", "Technical · dataset & benchmark tables"),
        ("pages/4_Dev_Diagnostics.py", "Stress test & audit", "🧪", "Technical · agent reliability & live train"),
    )),
)


def apply_theme() -> None:
    st.markdown(THEME_CSS, unsafe_allow_html=True)


def sidebar_header(current: str) -> None:
    """Clean, pure section navigation split into Interactive Demo vs. Technical & Research."""
    st.markdown(
        '<div class="brand"><div class="brand-logo">🛵</div><div>'
        '<div class="brand-name">Delivery Route RL</div>'
        '<div class="brand-sub">Smart routing agents</div></div></div>',
        unsafe_allow_html=True,
    )
    for group_label, items in NAV_GROUPS:
        st.markdown(f'<div class="nav-label">{group_label}</div>', unsafe_allow_html=True)
        for target, title, icon, desc in items:
            if target == current:
                st.markdown(
                    f'<div class="nav-current">'
                    f'<div class="nav-current-title">{icon} {title}</div>'
                    f'<div class="nav-desc">{desc}</div></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.page_link(target, label=title, icon=icon, help=desc)


def story_cards(items: list[tuple[str, str, str]]) -> None:
    cards = "".join(
        f'<div class="story-card"><div class="story-icon">{icon}</div>'
        f'<div class="story-title">{title}</div><div class="story-text">{text}</div></div>'
        for icon, title, text in items
    )
    st.markdown(f'<div class="story-grid">{cards}</div>', unsafe_allow_html=True)


def beginner_model_guide(models: list[tuple[str, str, str | None]]) -> None:
    cards = []
    for name, desc, badge in models:
        badge_html = f'<span class="guide-badge">{badge}</span>' if badge else ""
        pick_cls = " pick" if badge else ""
        cards.append(
            f'<div class="guide-card{pick_cls}">'
            f'<div class="guide-head"><span class="guide-name">{name}</span>{badge_html}</div>'
            f'<div class="guide-text">{desc}</div></div>'
        )
    st.markdown(f'<div class="guide-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def html_kpi(icon: str, label: str, value: str, sub: str = "", tone: str = "") -> str:
    return (
        f'<div class="kpi"><div class="kpi-label"><span>{icon}</span>{label}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-sub {tone}">{sub}</div></div>'
    )


def _strip_lead_emoji(text: str) -> str:
    """'🗺️ Street map' -> 'Street map' (drops a leading emoji token, keeps plain text untouched)."""
    head, _, rest = text.partition(" ")
    return rest if rest and not any(ch.isalnum() for ch in head) else text


def trip_chip_html(segments: list[tuple[str, str, str]]) -> str:
    """One-row summary card: [(label, value, detail), ...] rendered as divided columns.

    `value` is shown bold, `detail` (optional) muted after it. Leading emojis are dropped so the
    card reads as clean text; long values truncate with an ellipsis instead of wrapping.
    """
    from html import escape
    cells = []
    for label, value, detail in segments:
        extra = f'<span class="tc-detail"> · {escape(detail)}</span>' if detail else ""
        cells.append(
            f'<div class="tc-seg"><div class="tc-lbl">{escape(label)}</div>'
            f'<div class="tc-val">{escape(_strip_lead_emoji(value))}{extra}</div></div>'
        )
    return f'<div class="trip-chip">{"".join(cells)}</div>'


def split_trip_label(label: str) -> tuple[str, str]:
    """'🔥 Rush Hour Storm (Order #17 · 12 moves)' -> ('🔥 Rush Hour Storm', 'Order #17 · 12 moves')."""
    if label.endswith(")") and " (" in label:
        main, _, detail = label[:-1].rpartition(" (")
        return main, detail
    return label, ""


def section_title(title: str, sub: str = "") -> None:
    st.markdown(
        f'<div class="section-title">{title}</div>'
        + (f'<div class="section-sub">{sub}</div>' if sub else ""),
        unsafe_allow_html=True,
    )


def answer_card(label: str, title: str, text: str) -> None:
    st.markdown(
        f'<div class="answer"><div class="answer-label">{label}</div>'
        f'<div class="answer-title">{title}</div><div class="answer-text">{text}</div></div>',
        unsafe_allow_html=True,
    )


def learn_steps(steps: list[tuple[str, str]]) -> None:
    cards = "".join(
        f'<div class="learn-step"><b>{i}. {title}</b>{text}</div>'
        for i, (title, text) in enumerate(steps, 1)
    )
    st.markdown(f'<div class="learn-steps">{cards}</div>', unsafe_allow_html=True)


def page_hero(eyebrow: str, title: str, text: str) -> None:
    st.markdown(
        f'<div class="hero"><div class="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{text}</p></div>',
        unsafe_allow_html=True,
    )


def step_progress_bar(step_idx: int, steps: tuple[str, ...]) -> None:
    """Clean, non-button visual step indicator (1 -> 2 -> 3)."""
    parts = ['<div class="wiz-bar">']
    for i, title in enumerate(steps):
        if i > 0:
            line_cls = " done" if i <= step_idx else ""
            parts.append(f'<div class="wiz-line{line_cls}"></div>')
        cls = "active" if i == step_idx else ("done" if i < step_idx else "")
        badge = "✓" if i < step_idx else str(i + 1)
        parts.append(
            f'<div class="wiz-step {cls}"><span class="wiz-num">{badge}</span>'
            f'<span class="wiz-lbl">{title}</span></div>'
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def step_nav_footer(
    state_key: str,
    step_idx: int,
    steps: tuple[str, ...],
    next_page: tuple[str, str] | None = None,
) -> None:
    """Minimal bottom navigation directing smoothly from Step 1 -> Step 2 -> Step 3."""
    st.write("")
    st.divider()
    c_prev, c_mid, c_next = st.columns([1.2, 2.2, 1.8])
    with c_prev:
        if step_idx > 0:
            if st.button(f"← Back: {steps[step_idx - 1]}", width="stretch", key=f"{state_key}_prev_{step_idx}"):
                st.session_state[state_key] = step_idx - 1
                st.rerun()
    with c_mid:
        st.markdown(
            f'<div style="text-align:center;color:#6B7280;font-size:0.84rem;padding-top:8px;">'
            f'Step {step_idx + 1} of {len(steps)}</div>',
            unsafe_allow_html=True,
        )
    with c_next:
        if step_idx < len(steps) - 1:
            if st.button(
                f"Next: {steps[step_idx + 1]} →",
                type="primary",
                width="stretch",
                key=f"{state_key}_next_{step_idx}",
            ):
                st.session_state[state_key] = step_idx + 1
                st.rerun()
        elif next_page is not None:
            target, label = next_page
            st.page_link(target, label=f"Next: {label} →", icon="📦", width="stretch")


def leaflet_rider_js(map_var: str, primary: dict, baseline: dict | None = None) -> str:
    """Return client-side Leaflet JS that smoothly animates riders along real road coordinates.

    `primary` and optional `baseline` are dicts with keys:
      name (str), coords (list[[lat, lon]]), minutes (float), color (str).
    Runs at 60 FPS with arc-length interpolation and zero Streamlit reruns.
    """
    payload = json.dumps({"primary": primary, "baseline": baseline}, separators=(",", ":")).replace("</", "<\\/")
    return f"""
    <script>
    window.addEventListener("load", function() {{
        var mapObj = window["{map_var}"];
        if (!mapObj || typeof L === "undefined") return;
        var cfg = {payload};
        var pRoute = cfg.primary;
        var bRoute = cfg.baseline;
        if (!pRoute || !pRoute.coords || pRoute.coords.length < 2) return;

        function buildSpline(coords) {{
            var cum = [0], total = 0;
            for (var i = 1; i < coords.length; i++) {{
                var dLat = coords[i][0] - coords[i - 1][0];
                var dLon = coords[i][1] - coords[i - 1][1];
                total += Math.hypot(dLat, dLon);
                cum.push(total);
            }}
            return {{ coords: coords, cum: cum, total: Math.max(total, 1e-9) }};
        }}

        function sampleSpline(sp, frac) {{
            var f = Math.max(0, Math.min(1, frac));
            var target = f * sp.total;
            var lo = 0, hi = sp.cum.length - 1;
            while (lo < hi - 1) {{
                var mid = (lo + hi) >> 1;
                if (sp.cum[mid] <= target) lo = mid; else hi = mid;
            }}
            var segLen = Math.max(sp.cum[hi] - sp.cum[lo], 1e-9);
            var t = (target - sp.cum[lo]) / segLen;
            var a = sp.coords[lo], b = sp.coords[hi];
            var pt = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
            var trail = sp.coords.slice(0, lo + 1);
            trail.push(pt);
            return {{ pt: pt, trail: trail }};
        }}

        function makeRiderIcon(emoji, bg, border) {{
            return L.divIcon({{
                html: '<div style="width:30px;height:30px;border-radius:50%;background:' + bg
                    + ';border:2.5px solid ' + border + ';display:flex;align-items:center;'
                    + 'justify-content:center;font-size:15px;box-shadow:0 2px 8px rgba(15,23,42,.38);'
                    + 'transform:translate(-50%,-50%)">' + emoji + '</div>',
                iconSize: [30, 30],
                iconAnchor: [15, 15],
                className: ""
            }});
        }}

        var pSp = buildSpline(pRoute.coords);
        var bSp = (bRoute && bRoute.coords && bRoute.coords.length >= 2) ? buildSpline(bRoute.coords) : null;
        var pMin = Math.max(0.5, Number(pRoute.minutes || 10));
        var bMin = bSp ? Math.max(0.5, Number(bRoute.minutes || 10)) : pMin;
        var maxMin = Math.max(pMin, bMin);

        var pTrail = L.polyline([pRoute.coords[0]], {{
            color: pRoute.color || "#2563EB", weight: 6, opacity: 0.95, interactive: false
        }}).addTo(mapObj);
        var pMarker = L.marker(pRoute.coords[0], {{
            icon: makeRiderIcon("🛵", pRoute.color || "#2563EB", "#FFFFFF"),
            zIndexOffset: 1200,
            title: pRoute.name
        }}).addTo(mapObj);

        var bMarker = null;
        if (bSp) {{
            bMarker = L.marker(bRoute.coords[0], {{
                icon: makeRiderIcon("🛵", bRoute.color || "#A21CAF", "#FFFFFF"),
                zIndexOffset: 1100,
                title: bRoute.name
            }}).addTo(mapObj);
        }}

        // Floating sleek playback pill in top-right corner
        var speeds = [{{lbl: "1×", mult: 1}}, {{lbl: "2×", mult: 2}}, {{lbl: "0.5×", mult: 0.5}}];
        var speedIdx = 0, running = false, simMin = 0, lastTs = null, rafId = null;
        var baseDurationSec = 5.5; // Total real seconds for the slower rider at 1x

        var btnPlay, btnReset, btnSpeed, lblClock, lblStatus;
        var ctrl = L.control({{position: "topright"}});
        ctrl.onAdd = function() {{
            var box = L.DomUtil.create("div");
            box.style.cssText = "background:rgba(255,255,255,0.96);border:1px solid #CBD5E1;border-radius:12px;"
                + "padding:6px 9px;box-shadow:0 2px 10px rgba(15,23,42,.16);display:flex;align-items:center;"
                + "gap:6px;flex-wrap:wrap;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;"
                + "font-size:12px;color:#0F172A;";
            box.innerHTML =
                '<button id="ride-play" style="background:#EA580C;color:#fff;border:none;border-radius:8px;'
                + 'padding:5px 10px;font-weight:700;font-size:12px;cursor:pointer;">▶ Watch ride</button>'
                + '<button id="ride-reset" title="Restart" style="background:#fff;color:#334155;border:1px solid #CBD5E1;'
                + 'border-radius:8px;padding:4px 8px;font-weight:700;font-size:12px;cursor:pointer;">↺</button>'
                + '<button id="ride-speed" title="Speed" style="background:#fff;color:#334155;border:1px solid #CBD5E1;'
                + 'border-radius:8px;padding:4px 7px;font-weight:700;font-size:11.5px;cursor:pointer;">1×</button>'
                + '<span id="ride-clock" style="font-weight:700;font-variant-numeric:tabular-nums;color:#1E293B;margin-left:2px;">⏱️ 0.0 min</span>'
                + '<span id="ride-status" style="font-size:11px;font-weight:700;color:#15803D;display:none;"></span>';
            L.DomEvent.disableClickPropagation(box);
            L.DomEvent.disableScrollPropagation(box);
            btnPlay = box.querySelector("#ride-play");
            btnReset = box.querySelector("#ride-reset");
            btnSpeed = box.querySelector("#ride-speed");
            lblClock = box.querySelector("#ride-clock");
            lblStatus = box.querySelector("#ride-status");
            return box;
        }};
        ctrl.addTo(mapObj);

        function render(tMin) {{
            var pSample = sampleSpline(pSp, tMin / pMin);
            pMarker.setLatLng(pSample.pt);
            pTrail.setLatLngs(pSample.trail);
            if (bSp && bMarker) {{
                var bSample = sampleSpline(bSp, tMin / bMin);
                bMarker.setLatLng(bSample.pt);
            }}
            lblClock.textContent = "⏱️ " + tMin.toFixed(1) + " min";
            if (tMin >= pMin) {{
                lblStatus.style.display = "";
                lblStatus.textContent = (bSp && pMin < bMin && tMin < bMin)
                    ? ("✅ " + pRoute.name + " arrived first!")
                    : "✅ Arrived";
            }} else {{
                lblStatus.style.display = "none";
            }}
        }}

        function stop() {{
            running = false;
            lastTs = null;
            if (rafId) {{ cancelAnimationFrame(rafId); rafId = null; }}
            btnPlay.textContent = simMin >= maxMin ? "▶ Replay" : "▶ Watch ride";
        }}

        function tick(ts) {{
            if (!running) return;
            if (lastTs === null) lastTs = ts;
            var dt = Math.min(0.1, (ts - lastTs) / 1000);
            lastTs = ts;
            var minPerSec = (maxMin / baseDurationSec) * speeds[speedIdx].mult;
            simMin = Math.min(maxMin, simMin + dt * minPerSec);
            render(simMin);
            if (simMin >= maxMin) {{
                stop();
            }} else {{
                rafId = requestAnimationFrame(tick);
            }}
        }}

        btnPlay.addEventListener("click", function() {{
            if (running) {{ stop(); return; }}
            if (simMin >= maxMin) simMin = 0;
            running = true;
            lastTs = null;
            btnPlay.textContent = "❚❚ Pause";
            rafId = requestAnimationFrame(tick);
        }});
        btnReset.addEventListener("click", function() {{
            stop();
            simMin = 0;
            render(0);
        }});
        btnSpeed.addEventListener("click", function() {{
            speedIdx = (speedIdx + 1) % speeds.length;
            btnSpeed.textContent = speeds[speedIdx].lbl;
        }});
        render(0);
    }});
    </script>
    """
