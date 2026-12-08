"""Shared light theme, pure-navigation sidebar, and guided 4-step walkthrough helpers."""
from pathlib import Path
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
    .block-container { padding-top: 1.8rem; padding-bottom: 3rem; max-width: 1240px; }
    header[data-testid="stHeader"] { background: transparent; }
    section[data-testid="stSidebar"] { border-right: 1px solid var(--line); }
    section[data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }

    /* ---------- Sidebar (Pure navigation only) ---------- */
    .brand { display:flex; align-items:center; gap:10px; margin-bottom: 1rem; }
    .brand-logo {
        width: 38px; height: 38px; border-radius: 11px; background: var(--brand);
        display:flex; align-items:center; justify-content:center; font-size: 20px;
    }
    .brand-name { font-weight: 800; font-size: 1.04rem; color: var(--ink); line-height: 1.15; }
    .brand-sub { font-size: 0.76rem; color: var(--muted); }
    .nav-label {
        font-size: 0.7rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
        color: var(--muted); margin: 0.5rem 0 0.5rem;
    }
    section[data-testid="stSidebar"] [data-testid="stPageLink"] a {
        border: 1px solid var(--line); border-radius: 11px; padding: 10px 12px; margin-bottom: 8px;
        background: var(--surface); display: flex; align-items: center; min-height: 46px;
        width: 100%; box-sizing: border-box; font-weight: 600;
    }
    section[data-testid="stSidebar"] [data-testid="stPageLink"] a:hover {
        border-color: #FED7AA; background: #FFFBF7;
    }
    .nav-current {
        border: 1.5px solid var(--brand); background: var(--brand-soft); border-radius: 11px;
        padding: 10px 12px; margin-bottom: 8px;
    }
    .nav-current-title {
        display:flex; align-items:center; gap: 7px; font-weight: 700; font-size: 0.93rem; color: var(--ink);
    }
    .nav-here {
        margin-left: auto; font-size: 0.66rem; font-weight: 700; color: var(--brand); background: var(--surface);
        border-radius: 999px; padding: 2px 8px; white-space: nowrap;
    }
    .nav-desc { font-size: 0.77rem; color: var(--ink-2); margin-top: 3px; }

    /* ---------- Hero & Welcome ---------- */
    .hero h1 {
        font-size: 2rem; font-weight: 800; letter-spacing: -0.02em; color: var(--ink);
        margin: 0; padding: 0; line-height: 1.15;
    }
    .hero p { color: var(--muted); font-size: 1rem; margin: 0.35rem 0 0; max-width: 740px; }
    .eyebrow {
        font-size: 0.72rem; font-weight: 700; letter-spacing: 0.09em; text-transform: uppercase;
        color: var(--brand); margin-bottom: 0.25rem;
    }

    /* ---------- Story & Beginner Guide Cards ---------- */
    .story-grid {
        display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
        gap: 14px; margin: 1rem 0 1.4rem;
    }
    .story-card {
        background: var(--surface); border: 1px solid var(--line); border-radius: 14px;
        padding: 18px; box-shadow: 0 1px 2px rgba(17,24,39,0.04);
    }
    .story-icon { font-size: 1.6rem; margin-bottom: 8px; }
    .story-title { font-weight: 750; font-size: 1rem; color: var(--ink); margin-bottom: 5px; }
    .story-text { font-size: 0.88rem; color: var(--ink-2); line-height: 1.5; }

    .guide-grid {
        display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 12px; margin: 0.6rem 0 1.2rem;
    }
    .guide-card {
        background: var(--surface); border: 1px solid var(--line); border-radius: 12px;
        padding: 14px 15px;
    }
    .guide-card.pick { border-color: #FDBA74; background: #FFFBF7; }
    .guide-head { display:flex; align-items:center; justify-content:space-between; gap:6px; margin-bottom:5px; }
    .guide-name { font-weight: 750; font-size: 0.94rem; color: var(--ink); }
    .guide-badge {
        font-size: 0.67rem; font-weight: 700; padding: 2px 7px; border-radius: 999px;
        background: var(--brand-soft); color: var(--brand); white-space: nowrap;
    }
    .guide-text { font-size: 0.83rem; color: var(--ink-2); line-height: 1.45; }

    /* ---------- Control Card ---------- */
    .control-bar {
        background: var(--surface); border: 1px solid var(--line); border-radius: 14px;
        padding: 14px 16px 6px; margin-bottom: 1rem;
    }

    /* ---------- Chips ---------- */
    .chips { display:flex; flex-wrap:wrap; gap:8px; margin: 0.25rem 0 0.9rem; }
    .chip {
        display:inline-flex; align-items:center; gap:6px; background: var(--surface);
        border: 1px solid var(--line); border-radius: 999px; padding: 5px 12px;
        font-size: 0.83rem; color: var(--ink-2); font-weight: 500;
    }

    /* ---------- KPI cards ---------- */
    .kpi-grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 1rem; }
    .kpi {
        background: var(--surface); border: 1px solid var(--line); border-radius: 14px;
        padding: 16px 18px; box-shadow: 0 1px 2px rgba(17,24,39,0.04);
    }
    .kpi-label { font-size: 0.82rem; color: var(--muted); font-weight: 600; display:flex; align-items:center; gap:7px; }
    .kpi-value { font-size: 1.7rem; font-weight: 800; color: var(--ink); margin-top: 5px; letter-spacing: -0.01em; }
    .kpi-sub { font-size: 0.81rem; margin-top: 4px; color: var(--muted); }
    .kpi-sub.good { color: var(--good); font-weight: 600; }
    .kpi-sub.bad { color: var(--bad); font-weight: 600; }

    /* ---------- Panels & Timeline ---------- */
    .panel {
        background: var(--surface); border: 1px solid var(--line); border-radius: 14px;
        padding: 18px 18px 10px;
    }
    .panel-title { font-weight: 750; font-size: 1rem; color: var(--ink); margin-bottom: 2px; }
    .panel-sub { font-size: 0.8rem; color: var(--muted); margin-bottom: 12px; }
    .note {
        display:flex; gap:10px; align-items:flex-start; border-radius: 12px; padding: 10px 14px;
        font-size: 0.86rem; line-height: 1.45; color: var(--ink-2); margin: 0 0 12px;
        background: #EFF6FF; border: 1px solid #BFDBFE;
    }
    .note.warm { background: var(--brand-soft); border-color: #FED7AA; }
    .note b { color: var(--ink); }
    .note-icon { font-size: 1rem; line-height: 1.3; }
    .real-sim { display:flex; flex-wrap:wrap; gap: 6px 16px; font-size: 0.8rem; color: var(--muted); margin: 8px 2px 0; }
    .real-sim .tag { font-weight: 700; padding: 1px 8px; border-radius: 999px; margin-right: 4px; font-size: 0.72rem; }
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
    .pill { display:inline-block; font-size: 0.72rem; font-weight: 700; padding: 1px 8px; border-radius: 999px; margin-left: 6px; }
    .pill.good { background: var(--good-soft); color: var(--good); }
    .pill.bad { background: var(--bad-soft); color: var(--bad); }

    .facts { border-top: 1px solid var(--line-soft); margin-top: 4px; padding-top: 8px; }
    .fact { display:flex; justify-content: space-between; padding: 6px 0; font-size: 0.84rem; border-bottom: 1px solid var(--line-soft); gap: 10px; }
    .fact:last-child { border-bottom: none; }
    .fact span:first-child { color: var(--muted); }
    .fact span:last-child { color: var(--ink); font-weight: 600; text-align: right; }

    .section-title { font-size: 1.2rem; font-weight: 750; color: var(--ink); margin: 0.4rem 0 0.2rem; }
    .section-sub { font-size: 0.9rem; color: var(--muted); margin-bottom: 0.9rem; }

    .answer {
        background: var(--surface); border: 1px solid var(--line); border-left: 5px solid var(--good);
        border-radius: 14px; padding: 14px 18px; margin: 0.4rem 0 1.1rem;
        box-shadow: 0 1px 2px rgba(17,24,39,0.04);
    }
    .answer-label {
        font-size: 0.7rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: var(--good);
    }
    .answer-title { font-size: 1.22rem; font-weight: 800; color: var(--ink); margin: 2px 0 4px; }
    .answer-text { font-size: 0.9rem; color: var(--ink-2); line-height: 1.5; }

    .learn-steps { display:grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 10px; margin: 0.6rem 0 1rem; }
    .learn-step {
        background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: 12px 14px;
        font-size: 0.85rem; color: var(--ink-2); line-height: 1.45;
    }
    .learn-step b { display:block; color: var(--ink); font-size: 0.92rem; margin-bottom: 3px; }

    div[data-testid="stExpander"] details { background: var(--surface); border-radius: 12px; }
    .main iframe, section.stMain iframe { border-radius: 14px; border: 1px solid var(--line) !important; }
    </style>
"""

NAV_ITEMS = (
    ("app.py", "One delivery", "🛵", "1 restaurant → 1 customer"),
    ("pages/2_Multi_Order_D3QN.py", "Several deliveries", "📦", "1 rider serving 1–3 customers"),
    ("pages/3_Data_and_Experiments.py", "Data & experiments", "🔬", "Dataset & full test tables"),
)


def apply_theme() -> None:
    st.markdown(THEME_CSS, unsafe_allow_html=True)


def sidebar_header(current: str) -> None:
    """Pure section navigation in the sidebar — no form clutter."""
    st.markdown(
        '<div class="brand"><div class="brand-logo">🛵</div><div>'
        '<div class="brand-name">Delivery Route AI</div>'
        '<div class="brand-sub">Smart food delivery demo</div></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="nav-label">Sections</div>', unsafe_allow_html=True)
    items = list(NAV_ITEMS)
    dev_page = Path(__file__).resolve().parent / "pages" / "4_Dev_Diagnostics.py"
    if dev_page.is_file():
        items.append(("pages/4_Dev_Diagnostics.py", "Dev Diagnostics (temp)", "🛠️", "Delete file to hide"))
    for target, title, icon, desc in items:
        if target == current:
            st.markdown(
                f'<div class="nav-current">'
                f'<div class="nav-current-title">{icon} {title}'
                f'<span class="nav-here">Here</span></div>'
                f'<div class="nav-desc">{desc}</div></div>',
                unsafe_allow_html=True,
            )
        else:
            st.page_link(target, label=title, icon=icon, help=desc)


def guided_stepper(state_key: str, steps: tuple[str, ...]) -> int:
    """Clickable 4-step progress bar kept in sync with Next/Back buttons."""
    if state_key not in st.session_state or st.session_state[state_key] not in range(len(steps)):
        st.session_state[state_key] = 0

    current = st.session_state[state_key]
    cols = st.columns(len(steps), gap="small")
    for idx, label_text in enumerate(steps):
        is_active = idx == current
        btn_type = "primary" if is_active else "secondary"
        prefix = "● " if is_active else ("✓ " if idx < current else "")
        if cols[idx].button(
            f"{prefix}{label_text}",
            key=f"{state_key}_top_{idx}",
            type=btn_type,
            width="stretch",
        ):
            st.session_state[state_key] = idx
            st.rerun()
    st.divider()
    return st.session_state[state_key]


def step_footer(
    state_key: str,
    step_idx: int,
    steps: tuple[str, ...],
    next_page: tuple[str, str] | None = None,
) -> None:
    """Clean Back / Next walkthrough buttons at the bottom of each step."""
    st.write("")
    st.divider()
    col_back, _, col_next = st.columns([1.4, 2, 1.8])
    with col_back:
        if step_idx > 0:
            prev_label = steps[step_idx - 1].split("·", 1)[-1].strip()
            if st.button(f"← Back: {prev_label}", key=f"{state_key}_back_{step_idx}", width="stretch"):
                st.session_state[state_key] = step_idx - 1
                st.rerun()
    with col_next:
        if step_idx < len(steps) - 1:
            next_label = steps[step_idx + 1].split("·", 1)[-1].strip()
            if st.button(
                f"Next: {next_label} →",
                key=f"{state_key}_next_{step_idx}",
                type="primary",
                width="stretch",
            ):
                st.session_state[state_key] = step_idx + 1
                st.rerun()
        elif next_page is not None:
            target, btn_label = next_page
            if st.button(f"{btn_label} →", key=f"{state_key}_done_{step_idx}", type="primary", width="stretch"):
                st.switch_page(target)


def story_cards(items: list[tuple[str, str, str]]) -> None:
    """Three plain-English intro cards for zero-knowledge users."""
    cards = "".join(
        f'<div class="story-card"><div class="story-icon">{icon}</div>'
        f'<div class="story-title">{title}</div><div class="story-text">{text}</div></div>'
        for icon, title, text in items
    )
    st.markdown(f'<div class="story-grid">{cards}</div>', unsafe_allow_html=True)


def beginner_model_guide(models: list[tuple[str, str, str | None]]) -> None:
    """Short plain-English guide to the ML model names."""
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
