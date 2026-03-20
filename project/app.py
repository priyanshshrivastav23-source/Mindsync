"""
app.py
------
Streamlit UI for the AI-powered Talent Intelligence System.
Premium dark-theme UI with animated gauge, glassmorphism cards,
and rich explainability panels.
"""

from __future__ import annotations
import math
import streamlit as st
import pandas as pd

from github_parser import GitHubParser, CandidateProfile
from skill_extractor import SkillExtractor
from matcher import SkillMatcher, MatchReport


# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Talent Intelligence · Signal Verified",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─────────────────────────────────────────────────────────────────────────────
# Global CSS
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Reset & base ── */
*, *::before, *::after { box-sizing: border-box; }
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
    color: #e2e8f0;
}
.stApp { background: #080c14; }

/* ── Hide default streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1321 0%, #0a0f1e 100%) !important;
    border-right: 1px solid rgba(99,102,241,0.15) !important;
}
[data-testid="stSidebar"] .stButton > button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    font-size: 15px !important;
    padding: 14px !important;
    letter-spacing: 0.02em !important;
    transition: all 0.25s ease !important;
    box-shadow: 0 4px 20px rgba(99,102,241,0.3) !important;
}
[data-testid="stSidebar"] .stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px rgba(99,102,241,0.5) !important;
}
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stMarkdown p { color: #94a3b8 !important; font-size: 13px !important; }
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] textarea {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(99,102,241,0.25) !important;
    border-radius: 10px !important;
    color: #e2e8f0 !important;
    font-size: 14px !important;
}
[data-testid="stSidebar"] input:focus,
[data-testid="stSidebar"] textarea:focus {
    border-color: rgba(99,102,241,0.6) !important;
    box-shadow: 0 0 0 3px rgba(99,102,241,0.12) !important;
}

/* ── Main content ── */
.block-container { padding: 2rem 2.5rem !important; max-width: 1400px; }

/* ── Hero header ── */
.hero {
    background: linear-gradient(135deg, rgba(99,102,241,0.12) 0%, rgba(139,92,246,0.08) 50%, rgba(6,182,212,0.06) 100%);
    border: 1px solid rgba(99,102,241,0.2);
    border-radius: 20px;
    padding: 36px 40px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 280px; height: 280px;
    background: radial-gradient(circle, rgba(99,102,241,0.15) 0%, transparent 70%);
    border-radius: 50%;
}
.hero::after {
    content: '';
    position: absolute;
    bottom: -40px; left: 30%;
    width: 200px; height: 200px;
    background: radial-gradient(circle, rgba(6,182,212,0.1) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-title {
    font-size: 28px; font-weight: 800;
    background: linear-gradient(135deg, #a5b4fc, #c4b5fd, #67e8f9);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 6px 0;
}
.hero-sub { font-size: 14px; color: #64748b; letter-spacing: 0.03em; }
.hero-pills { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 16px; }
.hero-pill {
    font-size: 11px; font-weight: 600; letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 4px 12px; border-radius: 20px;
    border: 1px solid;
}
.hero-pill.indigo { color: #a5b4fc; border-color: rgba(165,180,252,0.3); background: rgba(99,102,241,0.08); }
.hero-pill.violet { color: #c4b5fd; border-color: rgba(196,181,253,0.3); background: rgba(139,92,246,0.08); }
.hero-pill.cyan   { color: #67e8f9; border-color: rgba(103,232,249,0.3); background: rgba(6,182,212,0.08); }

/* ── Glassmorphism card ── */
.glass {
    background: rgba(255,255,255,0.03);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px;
    padding: 24px;
}
.glass-indigo {
    background: linear-gradient(135deg, rgba(99,102,241,0.08), rgba(139,92,246,0.04));
    border-color: rgba(99,102,241,0.2);
}

/* ── Score gauge ── */
.gauge-wrap {
    display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    padding: 8px 0;
}
.gauge-label-text {
    font-size: 13px; font-weight: 600; letter-spacing: 0.08em;
    text-transform: uppercase; color: #64748b;
    margin-top: 10px;
}
.gauge-verdict {
    font-size: 15px; font-weight: 700;
    margin-top: 4px;
}

/* ── Stat pills row ── */
.stat-row { display: flex; gap: 12px; flex-wrap: wrap; margin: 16px 0; }
.stat-pill {
    flex: 1; min-width: 90px;
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 12px;
    padding: 14px 12px;
    text-align: center;
}
.stat-pill .val {
    font-size: 22px; font-weight: 700;
    font-family: 'JetBrains Mono', monospace;
    color: #a5b4fc;
    line-height: 1;
}
.stat-pill .lbl { font-size: 10px; font-weight: 500; color: #475569; margin-top: 4px; letter-spacing: 0.06em; text-transform: uppercase; }

/* ── Skill badges ── */
.badge-wrap { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
.badge {
    display: inline-flex; align-items: center; gap: 5px;
    border-radius: 8px; padding: 5px 12px;
    font-size: 12px; font-weight: 600;
    letter-spacing: 0.01em;
    border: 1px solid;
    white-space: nowrap;
}
.badge-green  { color: #4ade80; border-color: rgba(74,222,128,0.25); background: rgba(74,222,128,0.08); }
.badge-amber  { color: #fbbf24; border-color: rgba(251,191,36,0.25);  background: rgba(251,191,36,0.08); }
.badge-red    { color: #f87171; border-color: rgba(248,113,113,0.25); background: rgba(248,113,113,0.08); }
.badge-indigo { color: #a5b4fc; border-color: rgba(165,180,252,0.25); background: rgba(99,102,241,0.08); }

/* ── Section header ── */
.sec-header {
    display: flex; align-items: center; gap: 10px;
    font-size: 11px; font-weight: 700; letter-spacing: 0.1em;
    text-transform: uppercase; color: #475569;
    margin: 22px 0 10px 0;
    padding-bottom: 8px;
    border-bottom: 1px solid rgba(255,255,255,0.05);
}
.sec-dot {
    width: 6px; height: 6px; border-radius: 50%;
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    flex-shrink: 0;
}

/* ── Evidence card ── */
.ev-card {
    background: rgba(99,102,241,0.05);
    border: 1px solid rgba(99,102,241,0.15);
    border-left: 3px solid #6366f1;
    border-radius: 10px;
    padding: 14px 16px;
    margin: 6px 0;
    font-size: 13px;
    line-height: 1.7;
    color: #cbd5e1;
}
.ev-card strong { color: #a5b4fc; }
.ev-card code {
    font-family: 'JetBrains Mono', monospace;
    background: rgba(99,102,241,0.15);
    padding: 1px 5px; border-radius: 4px;
    font-size: 12px; color: #c4b5fd;
}

/* ── Match row ── */
.match-row {
    display: flex; align-items: center; gap: 12px;
    background: rgba(255,255,255,0.02);
    border: 1px solid rgba(255,255,255,0.05);
    border-radius: 10px;
    padding: 12px 16px;
    margin: 6px 0;
}
.match-icon { font-size: 16px; flex-shrink: 0; }
.match-skills { flex: 1; min-width: 0; }
.match-jskill { font-size: 13px; font-weight: 600; color: #e2e8f0; }
.match-cskill { font-size: 11px; color: #64748b; margin-top: 1px; font-family: 'JetBrains Mono', monospace; }
.match-score-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px; font-weight: 700;
    padding: 3px 10px; border-radius: 20px;
    flex-shrink: 0;
}
.match-score-high  { color: #4ade80; background: rgba(74,222,128,0.1);  border: 1px solid rgba(74,222,128,0.2); }
.match-score-mid   { color: #fbbf24; background: rgba(251,191,36,0.1);  border: 1px solid rgba(251,191,36,0.2); }
.match-bar { flex-shrink: 0; width: 80px; height: 4px; background: rgba(255,255,255,0.06); border-radius: 4px; overflow:hidden; }
.match-bar-fill { height: 100%; border-radius: 4px; }

/* ── Landing info cards ── */
.info-grid { display: flex; gap: 16px; flex-wrap: wrap; }
.info-card {
    flex: 1; min-width: 180px;
    background: rgba(255,255,255,0.02);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 14px;
    padding: 20px;
    position: relative; overflow: hidden;
}
.info-card::before {
    content: ''; position: absolute;
    top: 0; left: 0; right: 0; height: 2px;
}
.info-card.c1::before { background: linear-gradient(90deg, #6366f1, #8b5cf6); }
.info-card.c2::before { background: linear-gradient(90deg, #06b6d4, #3b82f6); }
.info-card.c3::before { background: linear-gradient(90deg, #10b981, #06b6d4); }
.info-card .ic-icon { font-size: 24px; margin-bottom: 10px; }
.info-card .ic-title { font-size: 14px; font-weight: 700; color: #e2e8f0; margin-bottom: 6px; }
.info-card .ic-body { font-size: 12px; color: #64748b; line-height: 1.6; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(255,255,255,0.02) !important;
    border-radius: 12px !important;
    padding: 4px !important;
    gap: 2px !important;
    border: 1px solid rgba(255,255,255,0.05) !important;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    color: #64748b !important;
    padding: 8px 18px !important;
    background: transparent !important;
}
.stTabs [aria-selected="true"] {
    background: rgba(99,102,241,0.15) !important;
    color: #a5b4fc !important;
}

/* ── Expanders ── */
[data-testid="stExpander"] {
    background: rgba(255,255,255,0.02) !important;
    border: 1px solid rgba(255,255,255,0.06) !important;
    border-radius: 10px !important;
    margin: 4px 0 !important;
}
[data-testid="stExpander"] summary { color: #94a3b8 !important; font-size: 13px !important; }

/* ── Status box ── */
[data-testid="stStatus"] {
    background: rgba(99,102,241,0.06) !important;
    border: 1px solid rgba(99,102,241,0.2) !important;
    border-radius: 12px !important;
}

/* ── Dataframe ── */
[data-testid="stDataFrame"] { border-radius: 12px !important; overflow: hidden !important; }

/* ── Divider ── */
hr { border-color: rgba(255,255,255,0.05) !important; }

/* ── Metric ── */
[data-testid="stMetric"] {
    background: rgba(255,255,255,0.02);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 12px;
    padding: 16px !important;
}
[data-testid="stMetricValue"] { color: #a5b4fc !important; font-size: 22px !important; }
[data-testid="stMetricLabel"] { color: #64748b !important; font-size: 11px !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(99,102,241,0.3); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Cached resources
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_matcher() -> SkillMatcher:
    return SkillMatcher()


# ─────────────────────────────────────────────────────────────────────────────
# SVG Circular Gauge
# ─────────────────────────────────────────────────────────────────────────────

def _gauge_color(score: float) -> tuple[str, str, str]:
    """Returns (arc_color, glow_color, verdict_text)."""
    if score >= 75:
        return "#4ade80", "rgba(74,222,128,0.25)", "Excellent Match"
    if score >= 55:
        return "#34d399", "rgba(52,211,153,0.2)",  "Good Match"
    if score >= 35:
        return "#fbbf24", "rgba(251,191,36,0.2)",  "Fair Match"
    return "#f87171", "rgba(248,113,113,0.2)", "Weak Match"


def render_gauge(score: float, size: int = 220) -> None:
    r = size // 2
    cx = cy = r
    stroke = 14
    inner_r = r - stroke - 8

    # Arc math (270° sweep from bottom-left)
    start_deg = 135
    end_deg   = 135 + 270 * (score / 100)

    def polar(deg: float, radius: float):
        rad = math.radians(deg)
        return cx + radius * math.cos(rad), cy + radius * math.sin(rad)

    def arc_path(deg_start, deg_end, radius):
        x1, y1 = polar(deg_start, radius)
        x2, y2 = polar(deg_end,   radius)
        large = 1 if (deg_end - deg_start) > 180 else 0
        return f"M {x1:.2f} {y1:.2f} A {radius} {radius} 0 {large} 1 {x2:.2f} {y2:.2f}"

    arc_r     = r - stroke // 2 - 4
    bg_path   = arc_path(135, 405, arc_r)
    fill_path = arc_path(135, end_deg, arc_r) if score > 0 else ""

    color, glow, verdict = _gauge_color(score)

    # Score text vertical position
    txt_y = cy + 10

    svg = f"""
    <svg width="{size}" height="{size}" viewBox="0 0 {size} {size}"
         xmlns="http://www.w3.org/2000/svg">
      <defs>
        <filter id="glow_{score:.0f}">
          <feGaussianBlur stdDeviation="4" result="blur"/>
          <feComposite in="SourceGraphic" in2="blur" operator="over"/>
        </filter>
        <linearGradient id="arcGrad" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stop-color="{color}"/>
          <stop offset="100%" stop-color="{color}88"/>
        </linearGradient>
      </defs>

      <!-- Outer glow circle -->
      <circle cx="{cx}" cy="{cy}" r="{inner_r - 4}"
              fill="{glow}" opacity="0.5"/>

      <!-- Track -->
      <path d="{bg_path}" fill="none"
            stroke="rgba(255,255,255,0.06)" stroke-width="{stroke}"
            stroke-linecap="round"/>

      <!-- Filled arc -->
      {"" if score == 0 else f'<path d="{fill_path}" fill="none" stroke="url(#arcGrad)" stroke-width="{stroke}" stroke-linecap="round" filter="url(#glow_{score:.0f})"/>'}

      <!-- Score number -->
      <text x="{cx}" y="{txt_y}" text-anchor="middle"
            font-family="Inter, sans-serif" font-size="38"
            font-weight="800" fill="{color}" dominant-baseline="middle">{score:.0f}</text>

      <!-- Percent symbol -->
      <text x="{cx + 26}" y="{txt_y - 10}" text-anchor="middle"
            font-family="Inter, sans-serif" font-size="14"
            font-weight="600" fill="{color}88">%</text>

      <!-- Label -->
      <text x="{cx}" y="{cy + 46}" text-anchor="middle"
            font-family="Inter, sans-serif" font-size="10"
            font-weight="600" fill="#475569" letter-spacing="2">MATCH SCORE</text>
    </svg>
    """

    st.markdown(
        f'<div class="gauge-wrap">{svg}'
        f'<div class="gauge-verdict" style="color:{color}">{verdict}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Component renders
# ─────────────────────────────────────────────────────────────────────────────

def render_hero():
    st.markdown("""
    <div class="hero">
      <div class="hero-title">🧠 Talent Intelligence System</div>
      <div class="hero-sub">Signal Extraction &amp; Verification · No Resumes · Full Explainability</div>
      <div class="hero-pills">
        <span class="hero-pill indigo">⚡ GitHub Signals</span>
        <span class="hero-pill violet">🔀 Semantic Matching</span>
        <span class="hero-pill cyan">🔍 Evidence-Backed</span>
      </div>
    </div>
    """, unsafe_allow_html=True)


def render_landing():
    st.markdown("""
    <div class="info-grid">
      <div class="info-card c1">
        <div class="ic-icon">🐙</div>
        <div class="ic-title">GitHub Signal Extraction</div>
        <div class="ic-body">Analyses public repos for languages, topics, commits, stars and forks to derive real skill evidence.</div>
      </div>
      <div class="info-card c2">
        <div class="ic-icon">🔀</div>
        <div class="ic-title">Semantic Skill Matching</div>
        <div class="ic-body">Uses <strong style="color:#67e8f9">all-MiniLM-L6-v2</strong> embeddings and cosine similarity for fuzzy, context-aware matching.</div>
      </div>
      <div class="info-card c3">
        <div class="ic-icon">🔍</div>
        <div class="ic-title">Explainable Reports</div>
        <div class="ic-body">Every score is backed by concrete repo names, commit counts and language percentages — zero black boxes.</div>
      </div>
    </div>
    <br/>
    <p style="text-align:center;color:#334155;font-size:13px;">
      ← Fill in the sidebar and click <strong style="color:#6366f1">Analyze Candidate</strong>
    </p>
    """, unsafe_allow_html=True)


def render_stat_row(profile: CandidateProfile, report: MatchReport):
    st.markdown(f"""
    <div class="stat-row">
      <div class="stat-pill">
        <div class="val">{report.activity_score:.0f}</div>
        <div class="lbl">Activity</div>
      </div>
      <div class="stat-pill">
        <div class="val">{report.complexity_score:.0f}</div>
        <div class="lbl">Complexity</div>
      </div>
      <div class="stat-pill">
        <div class="val">{profile.total_commits:,}</div>
        <div class="lbl">Commits</div>
      </div>
      <div class="stat-pill">
        <div class="val">{profile.total_stars:,}</div>
        <div class="lbl">Stars</div>
      </div>
      <div class="stat-pill">
        <div class="val">{len(profile.repos)}</div>
        <div class="lbl">Repos</div>
      </div>
      <div class="stat-pill">
        <div class="val">{len(profile.top_languages)}</div>
        <div class="lbl">Languages</div>
      </div>
    </div>
    """, unsafe_allow_html=True)


def _badge(text: str, cls: str, icon: str = "") -> str:
    return f'<span class="badge {cls}">{icon} {text}</span>' if icon else f'<span class="badge {cls}">{text}</span>'


def render_skill_section(report: MatchReport):
    matched_names  = [m.job_skill for m in report.matched_skills]
    partial_names  = [p.job_skill for p in report.partial_matches]
    missing_names  = report.missing_skills

    cols = st.columns([1, 1, 1])

    with cols[0]:
        st.markdown('<div class="sec-header"><div class="sec-dot"></div>Matched Skills</div>', unsafe_allow_html=True)
        if matched_names:
            badges = "".join(_badge(s, "badge-green", "✓") for s in matched_names)
            st.markdown(f'<div class="badge-wrap">{badges}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<span style="color:#475569;font-size:13px;">None detected</span>', unsafe_allow_html=True)

    with cols[1]:
        st.markdown('<div class="sec-header"><div class="sec-dot" style="background:#fbbf24"></div>Partial Matches</div>', unsafe_allow_html=True)
        if partial_names:
            badges = "".join(_badge(s, "badge-amber", "~") for s in partial_names)
            st.markdown(f'<div class="badge-wrap">{badges}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<span style="color:#475569;font-size:13px;">None</span>', unsafe_allow_html=True)

    with cols[2]:
        st.markdown('<div class="sec-header"><div class="sec-dot" style="background:#f87171"></div>Missing Skills</div>', unsafe_allow_html=True)
        if missing_names:
            badges = "".join(_badge(s, "badge-red", "✗") for s in missing_names)
            st.markdown(f'<div class="badge-wrap">{badges}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<span style="color:#4ade80;font-size:13px;">All skills covered ✓</span>', unsafe_allow_html=True)


def render_match_list(report: MatchReport):
    st.markdown('<div class="sec-header"><div class="sec-dot"></div>Skill Match Detail</div>', unsafe_allow_html=True)

    for m in sorted(report.matched_skills, key=lambda x: -x.similarity):
        pct = int(m.similarity * 100)
        bar_color = "#4ade80" if pct >= 80 else "#34d399"
        st.markdown(f"""
        <div class="match-row">
          <span class="match-icon">✅</span>
          <div class="match-skills">
            <div class="match-jskill">{m.job_skill}</div>
            <div class="match-cskill">matched → {m.candidate_skill}</div>
          </div>
          <div class="match-bar">
            <div class="match-bar-fill" style="width:{pct}%;background:{bar_color}"></div>
          </div>
          <span class="match-score-pill match-score-high">{pct}%</span>
        </div>
        """, unsafe_allow_html=True)

    for p in sorted(report.partial_matches, key=lambda x: -x.similarity):
        pct = int(p.similarity * 100)
        st.markdown(f"""
        <div class="match-row">
          <span class="match-icon">🟡</span>
          <div class="match-skills">
            <div class="match-jskill">{p.job_skill}</div>
            <div class="match-cskill">partial → {p.candidate_skill}</div>
          </div>
          <div class="match-bar">
            <div class="match-bar-fill" style="width:{pct}%;background:#fbbf24"></div>
          </div>
          <span class="match-score-pill match-score-mid">{pct}%</span>
        </div>
        """, unsafe_allow_html=True)

    for s in report.missing_skills:
        st.markdown(f"""
        <div class="match-row">
          <span class="match-icon">❌</span>
          <div class="match-skills">
            <div class="match-jskill" style="color:#64748b">{s}</div>
            <div class="match-cskill">not detected in GitHub activity</div>
          </div>
          <div class="match-bar">
            <div class="match-bar-fill" style="width:0%;background:#f87171"></div>
          </div>
          <span class="match-score-pill match-score-mid" style="color:#f87171;border-color:rgba(248,113,113,0.2);background:rgba(248,113,113,0.08)">0%</span>
        </div>
        """, unsafe_allow_html=True)


def render_evidence_tab(report: MatchReport):
    st.markdown('<div class="sec-header"><div class="sec-dot"></div>Evidence Summary</div>', unsafe_allow_html=True)
    if report.evidence_summary:
        st.markdown(
            f'<div class="ev-card">{report.evidence_summary}</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="sec-header"><div class="sec-dot"></div>Per-Skill Evidence</div>', unsafe_allow_html=True)
    for m in report.matched_skills:
        with st.expander(f"✅  {m.job_skill}  ↔  {m.candidate_skill}   ({m.similarity*100:.0f}% confidence)"):
            st.markdown(f'<div class="ev-card">{m.evidence_sentence}</div>', unsafe_allow_html=True)
            if m.evidence_repos:
                repos_html = "".join(f'<span class="badge badge-indigo">{r}</span> ' for r in m.evidence_repos)
                st.markdown(
                    f'<div style="margin-top:8px"><span style="color:#475569;font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.06em">Repos · </span>'
                    f'<div class="badge-wrap" style="display:inline-flex">{repos_html}</div></div>',
                    unsafe_allow_html=True,
                )

    for p in report.partial_matches:
        with st.expander(f"🟡  {p.job_skill}  —  partial match with  {p.candidate_skill}   ({p.similarity*100:.0f}%)"):
            st.markdown(f'<div class="ev-card" style="border-left-color:#fbbf24">{p.evidence_sentence}</div>', unsafe_allow_html=True)


def render_chart_tab(report: MatchReport):
    rows = (
        [{"Skill": m.job_skill, "Score": round(m.similarity * 100)} for m in report.matched_skills] +
        [{"Skill": p.job_skill, "Score": round(p.similarity * 100)} for p in report.partial_matches] +
        [{"Skill": s, "Score": 0} for s in report.missing_skills]
    )
    if not rows:
        st.info("No data to chart yet.")
        return

    df = pd.DataFrame(rows).sort_values("Score", ascending=False)
    st.markdown('<div class="sec-header"><div class="sec-dot"></div>Skill Match Scores</div>', unsafe_allow_html=True)
    st.bar_chart(df.set_index("Skill")["Score"], color="#6366f1", height=340)


def render_lang_tab(profile: CandidateProfile):
    if not profile.top_languages:
        st.info("No language data available.")
        return

    st.markdown('<div class="sec-header"><div class="sec-dot"></div>Language Distribution</div>', unsafe_allow_html=True)
    top = dict(list(profile.top_languages.items())[:12])
    df  = pd.DataFrame(list(top.items()), columns=["Language", "% of Code"])
    st.bar_chart(df.set_index("Language")["% of Code"], color="#06b6d4", height=300)

    st.markdown('<div class="sec-header"><div class="sec-dot"></div>All Detected Skills</div>', unsafe_allow_html=True)
    if profile.top_skills:
        badges = "".join(_badge(s, "badge-indigo") for s in profile.top_skills[:40])
        st.markdown(f'<div class="badge-wrap">{badges}</div>', unsafe_allow_html=True)


def render_raw_tab(profile: CandidateProfile, job_skills: list[str]):
    st.markdown('<div class="sec-header"><div class="sec-dot"></div>Candidate Profile</div>', unsafe_allow_html=True)
    st.json({
        "username": profile.username,
        "name": profile.name,
        "bio": profile.bio,
        "public_repos": profile.public_repos,
        "followers": profile.followers,
        "total_stars": profile.total_stars,
        "total_commits": profile.total_commits,
        "activity_score": profile.activity_score,
        "complexity_score": profile.complexity_score,
        "top_languages": profile.top_languages,
        "top_skills": profile.top_skills,
    })
    st.markdown('<div class="sec-header"><div class="sec-dot"></div>Extracted Job Skills</div>', unsafe_allow_html=True)
    st.json(job_skills)
    st.markdown('<div class="sec-header"><div class="sec-dot"></div>Repos Analysed</div>', unsafe_allow_html=True)
    repo_data = [
        {
            "repo": r.name,
            "stars": r.stars,
            "commits": r.commit_count,
            "languages": list(r.languages.keys()),
            "topics": r.topics,
            "url": r.url,
        }
        for r in profile.repos
    ]
    if repo_data:
        st.dataframe(pd.DataFrame(repo_data), use_container_width=True, height=320)


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

def build_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style="padding:8px 0 20px 0">
          <div style="font-size:22px;font-weight:800;
                      background:linear-gradient(135deg,#a5b4fc,#c4b5fd);
                      -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                      background-clip:text">
            🧠 TalentIQ
          </div>
          <div style="font-size:11px;color:#334155;margin-top:2px;letter-spacing:.06em;text-transform:uppercase">
            Signal · Verify · Match
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div style="font-size:11px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:#475569;margin-bottom:8px">Candidate</div>', unsafe_allow_html=True)
        github_username = st.text_input(
            "GitHub Username",
            placeholder="e.g. karpathy",
            label_visibility="collapsed",
        )
        github_token = st.text_input(
            "GitHub Token (optional)",
            type="password",
            placeholder="ghp_... (for higher rate limit)",
            label_visibility="visible",
        )

        st.markdown('<div style="margin-top:16px;font-size:11px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:#475569;margin-bottom:8px">Job Description</div>', unsafe_allow_html=True)
        job_description = st.text_area(
            "Job Description",
            height=240,
            placeholder="Paste the full job description here…\n\nExample:\n  • Python, Machine Learning\n  • PyTorch or TensorFlow\n  • Docker, REST APIs",
            label_visibility="collapsed",
        )

        st.markdown('<div style="margin-top:12px"></div>', unsafe_allow_html=True)
        gemini_key = st.text_input(
            "✨ Gemini API Key (optional)",
            type="password",
            help="Enables LLM-based skill extraction for richer accuracy",
        )

        st.markdown('<div style="margin-top:20px"></div>', unsafe_allow_html=True)
        analyze = st.button("🔍  Analyze Candidate", use_container_width=True, type="primary")

        st.markdown("""
        <div style="margin-top:28px;padding-top:16px;border-top:1px solid rgba(255,255,255,0.05)">
          <div style="font-size:10px;color:#334155;line-height:1.8">
            <b style="color:#475569">How it works</b><br/>
            1 · Fetch GitHub public repos<br/>
            2 · Extract skills from JD<br/>
            3 · Embed + cosine match<br/>
            4 · Generate evidence report
          </div>
        </div>
        """, unsafe_allow_html=True)

    return github_username.strip(), github_token.strip(), job_description.strip(), gemini_key.strip(), analyze


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    github_username, github_token, job_description, gemini_key, analyze = build_sidebar()

    render_hero()

    if not analyze:
        render_landing()
        return

    if not github_username:
        st.error("⚠️  Please enter a GitHub username in the sidebar.")
        return
    if not job_description:
        st.error("⚠️  Please paste a job description in the sidebar.")
        return

    # ── Pipeline ────────────────────────────────────────────────────────────

    with st.status("⚡ Running analysis pipeline…", expanded=True) as status:
        st.write("📡  Fetching GitHub profile…")
        try:
            parser  = GitHubParser(token=github_token or None)
            profile = parser.parse(github_username)
        except ValueError as e:
            st.error(str(e)); status.update(label="❌ Failed", state="error"); return
        except Exception as e:
            st.error(f"GitHub API error: {e}"); status.update(label="❌ Failed", state="error"); return

        st.write(f"✅  Found **{profile.name}** — {len(profile.repos)} original repos analysed")

        st.write("📝  Extracting required skills from job description…")
        extractor  = SkillExtractor(gemini_api_key=gemini_key or None)
        job_skills = extractor.extract(job_description)
        st.write(f"✅  Identified **{len(job_skills)}** required skills")

        st.write("🧮  Computing semantic matches…")
        matcher = load_matcher()
        report  = matcher.match(
            candidate_skills=profile.top_skills,
            job_skills=job_skills,
            skill_evidence=profile.skill_evidence,
            language_percentages=profile.top_languages,
            activity_score=profile.activity_score,
            complexity_score=profile.complexity_score,
            total_commits=profile.total_commits,
        )
        st.write(f"✅  Done — overall match **{report.overall_score:.0f}%**")
        status.update(label="✅  Analysis complete", state="complete")

    # ── Results layout ───────────────────────────────────────────────────────

    st.markdown(
        f'<div style="margin:8px 0 20px 0">'
        f'<span style="font-size:20px;font-weight:700;color:#e2e8f0">Results for </span>'
        f'<a href="https://github.com/{github_username}" target="_blank" '
        f'style="font-size:20px;font-weight:700;color:#a5b4fc;text-decoration:none">'
        f'@{github_username}</a>'
        f'<span style="margin-left:10px;font-size:13px;color:#475569">{profile.name}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Top row: gauge + skill sections
    col_gauge, col_skills = st.columns([1, 2], gap="large")

    with col_gauge:
        st.markdown('<div class="glass glass-indigo" style="padding:28px;text-align:center">', unsafe_allow_html=True)
        render_gauge(report.overall_score)

        c1, c2, c3 = st.columns(3)
        c1.metric("✅ Matched", len(report.matched_skills))
        c2.metric("🟡 Partial",  len(report.partial_matches))
        c3.metric("❌ Missing",  len(report.missing_skills))
        st.markdown('</div>', unsafe_allow_html=True)

        render_stat_row(profile, report)

    with col_skills:
        render_skill_section(report)
        st.markdown("<br/>", unsafe_allow_html=True)
        render_match_list(report)

    st.markdown("<br/>", unsafe_allow_html=True)

    # Tabs
    tab_ev, tab_chart, tab_lang, tab_raw = st.tabs(
        ["🔍  Evidence", "📊  Match Chart", "💻  Languages", "🗂  Raw Data"]
    )
    with tab_ev:    render_evidence_tab(report)
    with tab_chart: render_chart_tab(report)
    with tab_lang:  render_lang_tab(profile)
    with tab_raw:   render_raw_tab(profile, job_skills)


if __name__ == "__main__":
    main()
