"""Generate 3 flat-vector SVG schematic figures (and optional 350-DPI PNGs) in assets/figures/.

Always writes editable .svg sources. Rendering crisp 6.30-in (160 mm) 350-DPI PNGs
requires Playwright and a local Chrome or Edge browser (pre-rendered PNGs are bundled
in assets/figures/).
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "assets/figures"
FIG.mkdir(parents=True, exist_ok=True)

TARGET_W_IN = 160.0 / 25.4
TARGET_DPI = 350
TARGET_W_PX = round(TARGET_W_IN * TARGET_DPI)

INK = "#19354A"
MUTED = "#4B6175"
BLUE = "#2B5B84"
TEAL = "#147D73"
AMBER = "#C2612B"
RED = "#B94343"
WHITE = "#FFFFFF"

COMMON_DEFS = f"""
<defs>
  <style>
    text {{ font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; }}
    .ink {{ fill: {INK}; }}
    .wtxt {{ fill: {WHITE}; }}
    .serif {{ font-family: 'Georgia', 'Times New Roman', serif; }}
    .mono {{ font-family: 'Consolas', 'DejaVu Sans Mono', monospace; }}
    .title {{ font-size: 27px; font-weight: 700; }}
    .sec {{ font-size: 24px; font-weight: 700; }}
    .body {{ font-size: 20px; font-weight: 500; }}
    .sub {{ font-size: 18px; font-weight: 500; fill: {MUTED}; }}
    .small {{ font-size: 16.5px; font-weight: 500; fill: {MUTED}; }}
    .badge {{ font-size: 18px; font-weight: 700; }}
    .tag {{ font-size: 16px; font-weight: 700; }}
  </style>
  <marker id="arr-ink" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
    <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{INK}"/>
  </marker>
  <marker id="arr-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
    <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{TEAL}"/>
  </marker>
  <marker id="arr-amber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
    <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{AMBER}"/>
  </marker>
  <marker id="arr-red" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
    <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{RED}"/>
  </marker>
  <marker id="arr-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
    <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{BLUE}"/>
  </marker>
  <filter id="card-shadow" x="-3%" y="-4%" width="106%" height="112%">
    <feDropShadow dx="0" dy="2" stdDeviation="2.5" flood-color="#19354A" flood-opacity="0.06"/>
  </filter>
</defs>
"""


# ---------------------------------------------------------------------------
# Human-style outlined ACL icons (dark #1A1A1A strokes, zero glossy badges)
# ---------------------------------------------------------------------------
DARK = "#1A1A1A"
RED_CALL = "#C62828"


def _h_icon_user(cx: float, cy: float, s: float = 1.0) -> str:
    return f"""<g transform="translate({cx},{cy}) scale({s})">
      <circle cx="0" cy="-9" r="9.5" fill="#FDE4C8" stroke="{DARK}" stroke-width="2.4"/>
      <path d="M -9.5 -10.5 C -8.5 -20.5 8.5 -20.5 9.5 -10.5 C 5.5 -14 -5 -14 -9.5 -10.5 Z" fill="{DARK}"/>
      <path d="M -16 15 C -14 3 14 3 16 15 Z" fill="#90CAF9" stroke="{DARK}" stroke-width="2.4" stroke-linejoin="round"/>
    </g>"""


def _h_icon_film(cx: float, cy: float, s: float = 1.0, fill: str = "#BBDEFB") -> str:
    return f"""<g transform="translate({cx},{cy}) scale({s})">
      <rect x="-17" y="-12" width="34" height="25" rx="3" fill="{WHITE}" stroke="{DARK}" stroke-width="2.4"/>
      <rect x="-17" y="-12" width="34" height="9" rx="2" fill="{fill}" stroke="{DARK}" stroke-width="2.2"/>
      <line x1="-9" y1="-12" x2="-4" y2="-3" stroke="{DARK}" stroke-width="2.2"/>
      <line x1="3" y1="-12" x2="8" y2="-3" stroke="{DARK}" stroke-width="2.2"/>
      <polygon points="-4,1 7,6.5 -4,12" fill="{DARK}"/>
    </g>"""


def _h_icon_bio(cx: float, cy: float, s: float = 1.0, fill: str = "#C8E6C9") -> str:
    return f"""<g transform="translate({cx},{cy}) scale({s})">
      <path d="M -14 -16 L 6 -16 L 14 -8 L 14 16 L -14 16 Z" fill="{fill}" stroke="{DARK}" stroke-width="2.3" stroke-linejoin="round"/>
      <path d="M 6 -16 L 6 -8 L 14 -8" fill="{WHITE}" stroke="{DARK}" stroke-width="2.0" stroke-linejoin="round"/>
      <circle cx="0" cy="-1" r="4.5" fill="{WHITE}" stroke="{DARK}" stroke-width="1.9"/>
      <path d="M -8 11 C -7 4 7 4 8 11" fill="{WHITE}" stroke="{DARK}" stroke-width="1.9"/>
    </g>"""


def _h_icon_flame(cx: float, cy: float, s: float = 1.0) -> str:
    return f"""<g transform="translate({cx},{cy}) scale({s})">
      <path d="M 0 -17 C 6 -9 12.5 -1 12.5 8 C 12.5 14.5 6.8 18.5 0 18.5 C -6.8 18.5 -12.5 14.5 -12.5 8 C -12.5 2 -9.2 -2 -7.5 -4 C -7.5 0.5 -4.8 2.5 -4 2.5 C -5.2 -5.5 -2.8 -12 0 -17 Z"
            fill="none" stroke="#B45309" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M 0 -2 C 2.8 2.2 5.2 5.6 5.2 9.2 C 5.2 12.8 2.8 14.8 0 14.8 C -2.8 14.8 -5.2 12.8 -5.2 9.2 C -5.2 5.6 -2.8 2.2 0 -2 Z"
            fill="none" stroke="#B45309" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
    </g>"""


def _h_icon_snow(cx: float, cy: float, r: float = 15) -> str:
    parts = [f'<line x1="-{r}" y1="0" x2="{r}" y2="0" transform="rotate({d})" stroke="#1D6FA5" stroke-width="2.8" stroke-linecap="round"/>' for d in (0, 60, 120)]
    parts += [f'<path d="M {r*0.58} {-r*0.26} L {r*0.80} 0 L {r*0.58} {r*0.26}" fill="none" stroke="#1D6FA5" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" transform="rotate({d})"/>' for d in (0, 60, 120, 180, 240, 300)]
    return f'<g transform="translate({cx},{cy})">{"".join(parts)}</g>'


def _h_icon_search(cx: float, cy: float, s: float = 1.0) -> str:
    return f"""<g transform="translate({cx},{cy}) scale({s})">
      <circle cx="-3" cy="-3" r="10.5" fill="{WHITE}" stroke="{DARK}" stroke-width="3.0"/>
      <line x1="5" y1="5" x2="14" y2="14" stroke="{DARK}" stroke-width="4.0" stroke-linecap="round"/>
    </g>"""


def _h_icon_doc(x: float, y: float, w: float = 28, h: float = 34, fill: str = WHITE) -> str:
    f = 9
    return f"""<g transform="translate({x},{y})">
      <path d="M 0 0 L {w-f} 0 L {w} {f} L {w} {h} L 0 {h} Z" fill="{fill}" stroke="{DARK}" stroke-width="2.1" stroke-linejoin="round"/>
      <path d="M {w-f} 0 L {w-f} {f} L {w} {f}" fill="#E2E8F0" stroke="{DARK}" stroke-width="1.8" stroke-linejoin="round"/>
      <line x1="5" y1="15" x2="{w-5}" y2="15" stroke="{DARK}" stroke-width="1.8"/>
      <line x1="5" y1="22" x2="{w-7}" y2="22" stroke="{DARK}" stroke-width="1.8"/>
      <line x1="5" y1="28" x2="{w-10}" y2="28" stroke="{DARK}" stroke-width="1.8"/>
    </g>"""


def _h_check(cx: float, cy: float, r: float = 14) -> str:
    return f"""<g transform="translate({cx},{cy})">
      <circle cx="0" cy="0" r="{r}" fill="#2E7D32" stroke="{DARK}" stroke-width="2.0"/>
      <path d="M {-r*0.44} {r*0.04} L {-r*0.08} {r*0.38} L {r*0.46} {-r*0.34}" fill="none" stroke="{WHITE}" stroke-width="3.6" stroke-linecap="round" stroke-linejoin="round"/>
    </g>"""


def _h_cross(cx: float, cy: float, r: float = 14) -> str:
    d = r * 0.36
    return f"""<g transform="translate({cx},{cy})">
      <circle cx="0" cy="0" r="{r}" fill="{RED_CALL}" stroke="{DARK}" stroke-width="2.0"/>
      <path d="M {-d} {-d} L {d} {d} M {d} {-d} L {-d} {d}" fill="none" stroke="{WHITE}" stroke-width="3.6" stroke-linecap="round"/>
    </g>"""


# ---------------------------------------------------------------------------
# Figure 2: Study Fig 1 — Human ACL-style Teaser (large fonts, crisp lines)
# ---------------------------------------------------------------------------
def build_study_teaser_svg() -> str:
    # Exact verified 3-seed means for Dual + E + P (cond_dual_errpref_perm), 2Wiki-Confirm 4-hop (n=150)
    bar_max = 470
    bars = [
        ("Suff. stop",    0.00, RED_CALL,  "0.0%"),
        ("Conflict gate", 24.0, "#D97706", "24.0%"),
        ("Fixed k = 4",   88.67, "#1D6FA5", "88.7%"),
        ("Fixed k = 5",   96.44, "#2E7D32", "96.4%"),
    ]
    bar_rows = []
    for idx, (lbl, pct, col, txt) in enumerate(bars):
        y = 708 + idx * 46
        w = max(0, bar_max * pct / 100.0)
        bar_rows.append(f"""
        <text x="242" y="{y+24}" text-anchor="end" font-size="27" font-weight="700" fill="{DARK}">{lbl}</text>
        <rect x="260" y="{y}" width="{bar_max}" height="32" rx="4" fill="#ECEFF1" stroke="{DARK}" stroke-width="1.6"/>
        {f'<rect x="260" y="{y}" width="{w:.1f}" height="32" rx="3" fill="{col}" stroke="{DARK}" stroke-width="1.6"/>' if w > 0 else ''}
        <text x="{260 + bar_max + 16}" y="{y+25}" font-size="27" font-weight="800" fill="{col}">{txt}</text>
        """)

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 925" width="1600" height="925">
  {COMMON_DEFS}
  <rect x="0" y="0" width="1600" height="925" fill="{WHITE}"/>

  <!-- TOP: Question + 4-hop fictional chain -->
  <rect x="18" y="16" width="1564" height="224" rx="14" fill="#F4F8FC" stroke="{DARK}" stroke-width="2.4" stroke-dasharray="10,6"/>
  {_h_icon_user(68, 66, 1.15)}
  <rect x="108" y="34" width="1190" height="62" rx="12" fill="{WHITE}" stroke="{DARK}" stroke-width="2.2"/>
  <text x="132" y="75" class="serif" font-size="30" font-weight="700" fill="{DARK}">
    “Which film has the younger director, <tspan fill="#1D6FA5">Northbound</tspan> or <tspan fill="#C2591A">Summer Tide</tspan>?”
  </text>
  <rect x="1324" y="34" width="234" height="62" rx="10" fill="#E8F5E9" stroke="#2E7D32" stroke-width="2.4"/>
  <text x="1441" y="75" text-anchor="middle" font-size="27" font-weight="800" fill="#1B5E20">→ Northbound</text>

  <!-- Chain Left: d1 -> d3 -->
  <rect x="40" y="122" width="330" height="94" rx="10" fill="{WHITE}" stroke="#1D6FA5" stroke-width="2.5"/>
  {_h_icon_film(80, 169, 1.0, "#BBDEFB")}
  <text x="114" y="160" font-size="26" font-weight="800" fill="#1D6FA5">d₁  Northbound</text>
  <text x="114" y="196" font-size="24" font-weight="500" fill="{DARK}">Dir.: Elena Park</text>
  <line x1="370" y1="169" x2="416" y2="169" stroke="{DARK}" stroke-width="3.0" marker-end="url(#arr-ink)"/>

  <rect x="424" y="122" width="320" height="94" rx="10" fill="{WHITE}" stroke="#2E7D32" stroke-width="2.5"/>
  {_h_icon_bio(462, 169, 1.0, "#C8E6C9")}
  <text x="494" y="160" font-size="26" font-weight="800" fill="#1B5E20">d₃  Elena Park bio</text>
  <text x="494" y="196" font-size="24" font-weight="700" fill="#1B5E20">Born 1982 (younger)</text>

  <text x="800" y="179" text-anchor="middle" font-size="28" font-weight="800" fill="{DARK}">vs.</text>

  <!-- Chain Right: d2 -> d4 -->
  <rect x="856" y="122" width="338" height="94" rx="10" fill="{WHITE}" stroke="#C2591A" stroke-width="2.5"/>
  {_h_icon_film(896, 169, 1.0, "#FFE0B2")}
  <text x="930" y="160" font-size="26" font-weight="800" fill="#B45309">d₂  Summer Tide</text>
  <text x="930" y="196" font-size="24" font-weight="500" fill="{DARK}">Dir.: Daniel Cole</text>
  <line x1="1194" y1="169" x2="1238" y2="169" stroke="{DARK}" stroke-width="3.0" marker-end="url(#arr-ink)"/>

  <rect x="1246" y="122" width="314" height="94" rx="10" fill="{WHITE}" stroke="#2E7D32" stroke-width="2.5"/>
  {_h_icon_bio(1284, 169, 1.0, "#C8E6C9")}
  <text x="1316" y="160" font-size="26" font-weight="800" fill="#1B5E20">d₄  Daniel Cole bio</text>
  <text x="1316" y="196" font-size="24" font-weight="500" fill="{DARK}">Born 1975 (older)</text>

  <!-- Three down arrows -->
  <line x1="274" y1="242" x2="274" y2="278" stroke="{DARK}" stroke-width="2.8" marker-end="url(#arr-ink)"/>
  <line x1="800" y1="242" x2="800" y2="278" stroke="{DARK}" stroke-width="2.8" marker-end="url(#arr-ink)"/>
  <line x1="1326" y1="242" x2="1326" y2="278" stroke="{DARK}" stroke-width="2.8" marker-end="url(#arr-ink)"/>

  <!-- (a) Independent top-2 -->
  <rect x="18" y="286" width="504" height="332" rx="14" fill="#EDF5FC" stroke="{DARK}" stroke-width="2.4"/>
  <text x="42" y="341" font-size="31" font-weight="800" fill="{DARK}">(a) Independent top-2</text>
  <line x1="36" y1="364" x2="504" y2="364" stroke="{DARK}" stroke-width="1.6" stroke-dasharray="5,5"/>

  <rect x="66" y="388" width="184" height="62" rx="8" fill="{WHITE}" stroke="#1D6FA5" stroke-width="2.4"/>
  <text x="158" y="429" text-anchor="middle" font-size="27" font-weight="700" fill="#1D6FA5">d₁ (Film 1)</text>
  <rect x="290" y="388" width="184" height="62" rx="8" fill="{WHITE}" stroke="#C2591A" stroke-width="2.4"/>
  <text x="382" y="429" text-anchor="middle" font-size="27" font-weight="700" fill="#B45309">d₂ (Film 2)</text>

  <text x="270" y="492" text-anchor="middle" font-size="26" font-weight="700" fill="{DARK}">Fixed cutoff at k = 2</text>
  <text x="270" y="528" text-anchor="middle" font-size="24" font-style="italic" fill="#475569">d₃, d₄ never scored with prefix</text>

  {_h_cross(68, 578, 16)}
  <text x="98" y="588" font-size="27" font-weight="800" fill="{RED_CALL}">Both birth dates missing</text>

  <!-- (b) Sufficiency stopping -->
  <rect x="548" y="286" width="504" height="332" rx="14" fill="#FFF8E7" stroke="{DARK}" stroke-width="2.4"/>
  <text x="572" y="341" font-size="31" font-weight="800" fill="{DARK}">(b) Sufficiency stopping</text>
  <line x1="566" y1="364" x2="1034" y2="364" stroke="{DARK}" stroke-width="1.6" stroke-dasharray="5,5"/>

  <rect x="606" y="388" width="160" height="62" rx="8" fill="{WHITE}" stroke="#1D6FA5" stroke-width="2.4"/>
  <text x="686" y="429" text-anchor="middle" font-size="27" font-weight="700" fill="#1D6FA5">1. d₁</text>
  <line x1="766" y1="419" x2="824" y2="419" stroke="{DARK}" stroke-width="2.8" marker-end="url(#arr-ink)"/>
  <rect x="832" y="388" width="160" height="62" rx="8" fill="{WHITE}" stroke="#C2591A" stroke-width="2.4"/>
  <text x="912" y="429" text-anchor="middle" font-size="27" font-weight="700" fill="#B45309">2. d₂</text>

  <rect x="594" y="468" width="412" height="56" rx="8" fill="#FDF0EE" stroke="{RED_CALL}" stroke-width="2.6"/>
  <text x="800" y="505" text-anchor="middle" font-size="27" font-weight="800" fill="{RED_CALL}">A₂ ≥ τ  →  STOP EARLY!</text>

  {_h_cross(594, 578, 15)}
  <text x="622" y="588" font-size="25" font-weight="800" fill="{RED_CALL}">d₃, d₄ ranked next (recoverable)</text>

  <!-- (c) Conflict gate -->
  <rect x="1078" y="286" width="504" height="332" rx="14" fill="#EDF8F1" stroke="{DARK}" stroke-width="2.4"/>
  <text x="1102" y="341" font-size="31" font-weight="800" fill="{DARK}">(c) Conflict gate (ours)</text>
  <line x1="1096" y1="364" x2="1564" y2="364" stroke="{DARK}" stroke-width="1.6" stroke-dasharray="5,5"/>

  <rect x="1136" y="382" width="160" height="52" rx="8" fill="{WHITE}" stroke="#1D6FA5" stroke-width="2.4"/>
  <text x="1216" y="417" text-anchor="middle" font-size="26" font-weight="700" fill="#1D6FA5">1. d₁</text>
  <line x1="1296" y1="408" x2="1352" y2="408" stroke="{DARK}" stroke-width="2.8" marker-end="url(#arr-ink)"/>
  <rect x="1360" y="382" width="160" height="52" rx="8" fill="{WHITE}" stroke="#C2591A" stroke-width="2.4"/>
  <text x="1440" y="417" text-anchor="middle" font-size="26" font-weight="700" fill="#B45309">2. d₂</text>

  <text x="1330" y="468" text-anchor="middle" font-size="25" font-weight="800" fill="{RED_CALL}">A₂ ≥ τₛ &amp; peek G₂ ≥ γ → override!</text>

  <rect x="1136" y="484" width="160" height="52" rx="8" fill="{WHITE}" stroke="#2E7D32" stroke-width="2.4"/>
  <text x="1216" y="519" text-anchor="middle" font-size="26" font-weight="700" fill="#1B5E20">3. d₃</text>
  <line x1="1296" y1="510" x2="1352" y2="510" stroke="{DARK}" stroke-width="2.8" marker-end="url(#arr-ink)"/>
  <rect x="1360" y="484" width="160" height="52" rx="8" fill="{WHITE}" stroke="#2E7D32" stroke-width="2.4"/>
  <text x="1440" y="519" text-anchor="middle" font-size="26" font-weight="700" fill="#1B5E20">4. d₄</text>

  {_h_check(1124, 578, 15)}
  <text x="1152" y="588" font-size="25" font-weight="800" fill="#1B5E20">Complete chain → Northbound</text>

  <!-- BOTTOM: Real 3-seed empirical FCR bar strip (Dual + E + P only) -->
  <rect x="18" y="644" width="1564" height="262" rx="14" fill="{WHITE}" stroke="{DARK}" stroke-width="2.4"/>
  <text x="46" y="685" font-size="28" font-weight="800" fill="{DARK}">2Wiki-Confirm four-hop FCR  ·  Dual + E + P  (3-seed mean, n = 150)</text>
  {"".join(bar_rows)}

  <!-- Bold red insight box on right -->
  <rect x="866" y="706" width="690" height="172" rx="12" fill="#FDF0EE" stroke="{RED_CALL}" stroke-width="2.6"/>
  <text x="898" y="758" font-size="34" font-weight="800" fill="{RED_CALL}">0.0% → 96.4% on same ranking</text>
  <text x="898" y="806" font-size="26" font-weight="600" fill="{DARK}">All 4 gold passages appear in the top 5</text>
  <text x="898" y="844" font-size="26" font-weight="600" fill="{DARK}">steps on 96.4%, yet suff. stop halts on all.</text>
</svg>
"""


# ---------------------------------------------------------------------------
# Figure 3: Study Fig 2 — Human ACL-style Method Overview (large fonts!)
# ---------------------------------------------------------------------------
def build_study_overview_svg() -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 945" width="1600" height="945">
  {COMMON_DEFS}
  <rect x="0" y="0" width="1600" height="945" fill="{WHITE}"/>

  <!-- ZONE 1: Packing -->
  <rect x="18" y="18" width="464" height="752" rx="14" fill="#EDF5FC" stroke="{DARK}" stroke-width="2.4" stroke-dasharray="10,6"/>
  <text x="42" y="64" font-size="32" font-weight="800" fill="{DARK}">(1) Pack evidence</text>
  <line x1="36" y1="84" x2="464" y2="84" stroke="{DARK}" stroke-width="1.6"/>

  <!-- Question -->
  <rect x="38" y="106" width="424" height="96" rx="10" fill="{WHITE}" stroke="{DARK}" stroke-width="2.0"/>
  {_h_icon_user(78, 154, 1.0)}
  <text x="114" y="144" font-size="24" font-weight="800" fill="#1D6FA5">Question q:</text>
  <text x="114" y="180" font-size="24" font-weight="500" fill="{DARK}">Northbound vs. Summer Tide?</text>

  <!-- Prefix -->
  <text x="42" y="246" font-size="26" font-weight="800" fill="#1D6FA5">Prefix Sₜ (ordered):</text>
  <rect x="38" y="262" width="424" height="68" rx="10" fill="{WHITE}" stroke="#1D6FA5" stroke-width="2.4"/>
  {_h_icon_doc(54, 279, 26, 32, "#BBDEFB")}
  <text x="94" y="306" font-size="26" font-weight="700" fill="{DARK}">[1] d₁  Northbound</text>

  <!-- Remaining pool -->
  <text x="42" y="376" font-size="26" font-weight="800" fill="{DARK}">Remaining pool Rₜ:</text>
  <rect x="38" y="392" width="424" height="58" rx="8" fill="{WHITE}" stroke="#C2591A" stroke-width="2.2"/>
  <text x="58" y="431" font-size="25" font-weight="700" fill="{DARK}"><tspan fill="#B45309">d₂</tspan>  Summer Tide (dir. Cole)</text>

  <rect x="38" y="462" width="424" height="58" rx="8" fill="{WHITE}" stroke="#2E7D32" stroke-width="2.2"/>
  <text x="58" y="501" font-size="25" font-weight="700" fill="{DARK}"><tspan fill="#1B5E20">d₃</tspan>  Elena Park (born 1982)</text>

  <rect x="38" y="532" width="424" height="58" rx="8" fill="{WHITE}" stroke="#2E7D32" stroke-width="2.2"/>
  <text x="58" y="571" font-size="25" font-weight="700" fill="{DARK}"><tspan fill="#1B5E20">d₄</tspan>  Daniel Cole (born 1975)</text>

  <!-- Token budget bar -->
  <text x="42" y="636" font-size="25" font-weight="800" fill="#1D6FA5">Protected packing (L ≤ 1024)</text>
  <rect x="38" y="652" width="84" height="52" rx="6" fill="#BBDEFB" stroke="{DARK}" stroke-width="2.0"/>
  <text x="80" y="687" text-anchor="middle" font-size="24" font-weight="800" fill="{DARK}">q</text>

  <rect x="128" y="652" width="132" height="52" rx="6" fill="#ECEFF1" stroke="{DARK}" stroke-width="2.0"/>
  <text x="194" y="687" text-anchor="middle" font-size="24" font-weight="700" fill="{DARK}">Sₜ</text>

  <rect x="266" y="652" width="196" height="52" rx="6" fill="#C8E6C9" stroke="{DARK}" stroke-width="2.2"/>
  <text x="364" y="687" text-anchor="middle" font-size="24" font-weight="800" fill="#1B5E20">cand. d</text>
  <text x="42" y="742" font-size="24" font-weight="500" fill="#334155">Prefix trimmed before cand. d</text>

  <!-- Arrow 1 -> 2 -->
  <line x1="484" y1="394" x2="518" y2="394" stroke="{DARK}" stroke-width="3.2" marker-end="url(#arr-ink)"/>

  <!-- ZONE 2: Shared Dual-Head Encoder -->
  <rect x="524" y="18" width="546" height="752" rx="14" fill="#FFF8E7" stroke="{DARK}" stroke-width="2.4" stroke-dasharray="10,6"/>
  <text x="548" y="64" font-size="32" font-weight="800" fill="{DARK}">(2) Shared dual-head encoder</text>
  <line x1="542" y1="84" x2="1052" y2="84" stroke="{DARK}" stroke-width="1.6"/>

  <!-- Single trainable encoder -->
  <rect x="548" y="108" width="498" height="126" rx="12" fill="{WHITE}" stroke="{DARK}" stroke-width="2.5"/>
  {_h_icon_flame(596, 171, 1.25)}
  <text x="634" y="158" font-size="28" font-weight="800" fill="{DARK}">149M ModernBERT</text>
  <text x="634" y="196" font-size="24" font-weight="500" fill="#334155">GTE-init · fine-tuned · mean pool</text>

  <!-- Branch arrows -->
  <line x1="712" y1="234" x2="670" y2="278" stroke="{DARK}" stroke-width="2.8" marker-end="url(#arr-ink)"/>
  <line x1="882" y1="234" x2="924" y2="278" stroke="{DARK}" stroke-width="2.8" marker-end="url(#arr-ink)"/>

  <rect x="550" y="284" width="234" height="58" rx="8" fill="#C8E6C9" stroke="{DARK}" stroke-width="2.2"/>
  <text x="667" y="323" text-anchor="middle" font-size="27" font-weight="800" fill="#1B5E20">Gain gₜ(d)</text>

  <rect x="810" y="284" width="234" height="58" rx="8" fill="#FFE0B2" stroke="{DARK}" stroke-width="2.2"/>
  <text x="927" y="323" text-anchor="middle" font-size="27" font-weight="800" fill="#9A3412">Suff. aₜ(d)</text>

  <!-- Score bars -->
  <rect x="548" y="366" width="498" height="202" rx="10" fill="{WHITE}" stroke="{DARK}" stroke-width="2.0"/>
  <text x="568" y="403" font-size="24" font-weight="800" fill="#334155">Scores after [d₁] Northbound:</text>

  <rect x="560" y="420" width="474" height="44" rx="6" fill="#E8F5E9" stroke="#2E7D32" stroke-width="1.8"/>
  <text x="576" y="452" font-size="26" font-weight="800" fill="{DARK}">d₂</text>
  <rect x="622" y="430" width="166" height="24" rx="4" fill="#2E7D32" stroke="{DARK}" stroke-width="1.4"/>
  <rect x="854" y="430" width="162" height="24" rx="4" fill="#E65100" stroke="{DARK}" stroke-width="1.4"/>

  <text x="576" y="499" font-size="26" font-weight="800" fill="{DARK}">d₃</text>
  <rect x="622" y="477" width="124" height="24" rx="4" fill="#81C784" stroke="{DARK}" stroke-width="1.2"/>
  <rect x="854" y="477" width="52" height="24" rx="4" fill="#FFCC80" stroke="{DARK}" stroke-width="1.2"/>

  <text x="576" y="546" font-size="26" font-weight="800" fill="{DARK}">d₄</text>
  <rect x="622" y="524" width="98" height="24" rx="4" fill="#A5D6A7" stroke="{DARK}" stroke-width="1.2"/>
  <rect x="854" y="524" width="44" height="24" rx="4" fill="#FFE0B2" stroke="{DARK}" stroke-width="1.2"/>

  <!-- Bold red conflict callout -->
  <rect x="548" y="592" width="498" height="154" rx="10" fill="#FDF0EE" stroke="{RED_CALL}" stroke-width="2.6"/>
  <text x="574" y="634" font-size="27" font-weight="800" fill="{RED_CALL}">Conflict after picking d₂!</text>
  <text x="574" y="678" font-size="26" font-weight="700" fill="{DARK}">Suff.: <tspan fill="#9A3412">A₂ ≥ τₛ</tspan>  (wants stop)</text>
  <text x="574" y="720" font-size="26" font-weight="700" fill="{DARK}">Peek d₃: <tspan fill="#1B5E20">G₂ ≥ γ</tspan>  → override!</text>

  <!-- Arrow 2 -> 3 -->
  <line x1="1072" y1="394" x2="1106" y2="394" stroke="{DARK}" stroke-width="3.2" marker-end="url(#arr-ink)"/>

  <!-- ZONE 3: Controller & Reader -->
  <rect x="1112" y="18" width="470" height="752" rx="14" fill="#EDF8F1" stroke="{DARK}" stroke-width="2.4" stroke-dasharray="10,6"/>
  <text x="1136" y="64" font-size="32" font-weight="800" fill="{DARK}">(3) Stop &amp; reader</text>
  <line x1="1130" y1="84" x2="1564" y2="84" stroke="{DARK}" stroke-width="1.6"/>

  <!-- Append -->
  <rect x="1166" y="108" width="362" height="62" rx="10" fill="{WHITE}" stroke="{DARK}" stroke-width="2.4"/>
  <text x="1347" y="149" text-anchor="middle" font-size="26" font-weight="800" fill="{DARK}">Pick dₜ = argmax gₜ₋₁(d)</text>

  <line x1="1347" y1="170" x2="1347" y2="206" stroke="{DARK}" stroke-width="2.8" marker-end="url(#arr-ink)"/>

  <!-- Diamond 1 -->
  <polygon points="1347,210 1484,270 1347,330 1210,270" fill="{WHITE}" stroke="#9A3412" stroke-width="2.6"/>
  <text x="1347" y="279" text-anchor="middle" font-size="27" font-weight="800" fill="#9A3412">Aₜ ≥ τₛ ?</text>

  <!-- No loop -->
  <line x1="1210" y1="270" x2="1138" y2="270" stroke="#1D6FA5" stroke-width="2.8"/>
  <line x1="1138" y1="270" x2="1138" y2="139" stroke="#1D6FA5" stroke-width="2.8"/>
  <line x1="1138" y1="139" x2="1162" y2="139" stroke="#1D6FA5" stroke-width="2.8" marker-end="url(#arr-blue)"/>
  <text x="1146" y="296" font-size="22" font-weight="800" fill="#1D6FA5">No (t&lt;K)</text>

  <!-- Yes -> Diamond 2 -->
  <line x1="1347" y1="330" x2="1347" y2="374" stroke="{DARK}" stroke-width="2.8" marker-end="url(#arr-ink)"/>
  <text x="1364" y="360" font-size="24" font-weight="700" fill="{DARK}">Yes (t &lt; K)</text>

  <polygon points="1347,378 1484,438 1347,498 1210,438" fill="{WHITE}" stroke="#1B5E20" stroke-width="2.6"/>
  <text x="1347" y="447" text-anchor="middle" font-size="27" font-weight="800" fill="#1B5E20">Gₜ ≥ γ ?</text>

  <!-- Yes override + cache -->
  <line x1="1484" y1="438" x2="1556" y2="438" stroke="#2E7D32" stroke-width="2.8"/>
  <line x1="1556" y1="438" x2="1556" y2="139" stroke="#2E7D32" stroke-width="2.8"/>
  <line x1="1556" y1="139" x2="1532" y2="139" stroke="#2E7D32" stroke-width="2.8" marker-end="url(#arr-teal)"/>
  <text x="1508" y="424" text-anchor="middle" font-size="24" font-weight="800" fill="#1B5E20">Yes</text>
  <rect x="1482" y="294" width="90" height="64" rx="6" fill="{WHITE}" stroke="#2E7D32" stroke-width="2.0"/>
  <text x="1527" y="321" text-anchor="middle" font-size="22.5" font-weight="800" fill="#1B5E20">reuse</text>
  <text x="1527" y="347" text-anchor="middle" font-size="22.5" font-weight="800" fill="#1B5E20">cache</text>

  <!-- No -> Reader -->
  <line x1="1347" y1="498" x2="1347" y2="546" stroke="{DARK}" stroke-width="2.8" marker-end="url(#arr-ink)"/>
  <text x="1364" y="532" font-size="23" font-weight="700" fill="{DARK}">No (accept)</text>

  <rect x="1144" y="552" width="406" height="98" rx="12" fill="{WHITE}" stroke="{DARK}" stroke-width="2.5"/>
  {_h_icon_snow(1190, 601, 16)}
  <text x="1224" y="592" font-size="27" font-weight="800" fill="{DARK}">STOP → Frozen reader</text>
  <text x="1224" y="629" font-size="24" font-weight="500" fill="#334155">Qwen2.5-7B / Llama-3.1-8B</text>

  <!-- Budget exhausted -->
  <rect x="1144" y="672" width="406" height="76" rx="10" fill="#FFF8E7" stroke="#C2591A" stroke-width="2.2" stroke-dasharray="6,4"/>
  <text x="1347" y="706" text-anchor="middle" font-size="25" font-weight="800" fill="#9A3412">Budget exhausted (t = K)</text>
  <text x="1347" y="736" text-anchor="middle" font-size="23.5" font-weight="500" fill="{DARK}">if Aₜ &lt; τₛ → optional recovery</text>

  <!-- Down arrow to recovery strip -->
  <line x1="1347" y1="770" x2="1347" y2="808" stroke="{RED_CALL}" stroke-width="3.2" marker-end="url(#arr-red)"/>

  <!-- BOTTOM: Optional BM25 Recovery -->
  <rect x="18" y="814" width="1564" height="112" rx="14" fill="#FFF8E7" stroke="{DARK}" stroke-width="2.4" stroke-dasharray="10,6"/>
  {_h_icon_search(68, 870, 1.3)}
  <text x="110" y="858" font-size="27" font-weight="800" fill="#9A3412">Optional one-shot BM25 recovery (only if budget exhausted without stop)</text>
  <text x="110" y="900" font-size="26" font-weight="600" fill="{DARK}">Query: q + top-2 titles   →   BM25 (≤ 5 new docs, exclude_docs)   →   rerun Select once</text>
</svg>
"""



# ---------------------------------------------------------------------------
# Figure 4: Study Fig 3 — Human ACL-style Training Supervision Schematic
# ---------------------------------------------------------------------------
def build_study_supervision_svg() -> str:
    # Canvas width = 1600 px printed at 453.56 pt (160 mm) -> 1 px = 0.28348 pt.
    # All normal text >= 26.5 px (>= 7.51 pt printed); sub/superscripts >= 19 px.
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 950" width="1600" height="950">
  {COMMON_DEFS}
  <rect x="0" y="0" width="1600" height="950" fill="{WHITE}"/>

  <!-- TOP ZONE (a): Five structural supervision regimes (dashed pastel blue) -->
  <rect x="18" y="18" width="1564" height="558" rx="14" fill="#F4F8FC" stroke="{DARK}" stroke-width="2.4" stroke-dasharray="10,6"/>
  <text x="44" y="70" font-size="31" font-weight="800" fill="{DARK}">(a) Five structural supervision regimes</text>
  <rect x="1152" y="34" width="402" height="48" rx="10" fill="{WHITE}" stroke="#1D6FA5" stroke-width="2.2"/>
  <text x="1353" y="67" text-anchor="middle" font-size="26.5" font-weight="700" fill="#1D6FA5">2H + 6 examples / question</text>

  <!-- Inner table card -->
  <rect x="38" y="98" width="1524" height="404" rx="10" fill="{WHITE}" stroke="{DARK}" stroke-width="2.0"/>
  <!-- Header row -->
  <path d="M 38 108 Q 38 98 48 98 L 1552 98 Q 1562 98 1562 108 L 1562 158 L 38 158 Z" fill="#EDF5FC"/>
  <line x1="38" y1="158" x2="1562" y2="158" stroke="{DARK}" stroke-width="2.0"/>
  <text x="58" y="138" font-size="27" font-weight="800" fill="{DARK}">Regime (count)</text>
  <text x="475" y="138" font-size="27" font-weight="800" fill="{DARK}">Prefix S<tspan dy="5" font-size="19">t</tspan><tspan dy="-5"> + candidate d</tspan></text>
  <text x="1075" y="138" font-size="27" font-weight="800" fill="{DARK}">(g, a) target</text>

  <!-- Row 1: Progressive chain (2H) -->
  <rect x="40" y="160" width="1520" height="68" fill="{WHITE}"/>
  <line x1="38" y1="228" x2="1562" y2="228" stroke="#CBD5E1" stroke-width="1.5"/>
  <text x="58" y="203" font-size="27" font-weight="700" fill="{DARK}">1. Progressive chain (2H)</text>
  <text x="475" y="203" font-size="27" font-weight="500" fill="{DARK}">(G<tspan dy="5" font-size="19">1:k</tspan><tspan dy="-5">, g</tspan><tspan dy="5" font-size="19">k+1</tspan><tspan dy="-5">)  |  (G</tspan><tspan dy="5" font-size="19">1:k</tspan><tspan dy="-5">, h)</tspan></text>
  <text x="1075" y="203" font-size="27" font-weight="800" fill="#1B5E20">(1, 1[k = H−1])  |  (0, 0)</text>

  <!-- Row 2: Equal-length swap (1) -->
  <rect x="40" y="229" width="1520" height="68" fill="#F8FAFC"/>
  <line x1="38" y1="297" x2="1562" y2="297" stroke="#CBD5E1" stroke-width="1.5"/>
  <text x="58" y="272" font-size="27" font-weight="700" fill="{DARK}">2. Equal-length swap (1)</text>
  <text x="475" y="272" font-size="27" font-weight="500" fill="{DARK}">(G<tspan dy="5" font-size="19">1:H−1</tspan><tspan dy="-5"> w/ m</tspan><tspan dy="5" font-size="19">1</tspan><tspan dy="-5">@j, g</tspan><tspan dy="5" font-size="19">H</tspan><tspan dy="-5">)</tspan></text>
  <text x="1075" y="272" font-size="27" font-weight="800" fill="#B45309">(1, 0)  [blocks slot cue]</text>

  <!-- Row 3: Duplicate suppression (1) -->
  <rect x="40" y="298" width="1520" height="68" fill="{WHITE}"/>
  <line x1="38" y1="366" x2="1562" y2="366" stroke="#CBD5E1" stroke-width="1.5"/>
  <text x="58" y="341" font-size="27" font-weight="700" fill="{DARK}">3. Duplicate suppression (1)</text>
  <text x="475" y="341" font-size="27" font-weight="500" fill="{DARK}">([g<tspan dy="5" font-size="19">1</tspan><tspan dy="-5">], g</tspan><tspan dy="5" font-size="19">1</tspan><tspan dy="-5">)  [already selected]</tspan></text>
  <text x="1075" y="341" font-size="27" font-weight="800" fill="{RED_CALL}">(0, 0)  [no re-select]</text>

  <!-- Row 4: Noisy complete, len H+1 (2) -->
  <rect x="40" y="367" width="1520" height="68" fill="#F8FAFC"/>
  <line x1="38" y1="435" x2="1562" y2="435" stroke="#CBD5E1" stroke-width="1.5"/>
  <text x="58" y="410" font-size="27" font-weight="700" fill="{DARK}">4. Noisy complete, H+1 (2)</text>
  <text x="475" y="410" font-size="27" font-weight="500" fill="{DARK}">(G<tspan dy="5" font-size="19">1:H−1</tspan><tspan dy="-5"> + m</tspan><tspan dy="5" font-size="19">1</tspan><tspan dy="-5">, g</tspan><tspan dy="5" font-size="19">H</tspan><tspan dy="-5">)  |  (G, h</tspan><tspan dy="5" font-size="19">1</tspan><tspan dy="-5">)</tspan></text>
  <text x="1075" y="410" font-size="27" font-weight="800" fill="#1B5E20">(1, 1)  |  (0, 1)</text>

  <!-- Row 5: Noisy incomp., len H+1 (2) -->
  <rect x="40" y="436" width="1520" height="64" rx="0" fill="{WHITE}"/>
  <text x="58" y="479" font-size="27" font-weight="700" fill="{DARK}">5. Noisy incomp., H+1 (2)</text>
  <text x="475" y="479" font-size="27" font-weight="500" fill="{DARK}">(p<tspan dy="5" font-size="19">neg</tspan><tspan dy="-5"> + m</tspan><tspan dy="5" font-size="19">2</tspan><tspan dy="-5">, g</tspan><tspan dy="5" font-size="19">H</tspan><tspan dy="-5">)  |  (p</tspan><tspan dy="5" font-size="19">neg</tspan><tspan dy="-5"> + h</tspan><tspan dy="5" font-size="19">2</tspan><tspan dy="-5">, d</tspan><tspan dy="-6" font-size="19">−</tspan><tspan dy="6">)</tspan></text>
  <text x="1075" y="479" font-size="27" font-weight="800" fill="#475569">(1, 0)  |  (0, 0)</text>

  <!-- Re-stroke rounded inner table outer border cleanly above alternating fills -->
  <rect x="38" y="98" width="1524" height="404" rx="10" fill="none" stroke="{DARK}" stroke-width="2.0"/>

  <!-- Footer note -->
  <text x="800" y="549" text-anchor="middle" font-size="26.5" font-style="italic" fill="#475569">
    No answers, support flags, or decompositions exposed;  p<tspan dy="5" font-size="19">neg</tspan><tspan dy="-5"> = len H−1 swap prefix.</tspan>
  </text>

  <!-- BOTTOM SECTION (b): 2x2 mechanistic training treatments -->
  <text x="24" y="630" font-size="31" font-weight="800" fill="{DARK}">(b) 2×2 mechanistic training treatments  (matched 2,630 optimizer steps)</text>

  <!-- Left card: Treatment 1: errpref -->
  <rect x="18" y="656" width="770" height="272" rx="14" fill="#FFF8E7" stroke="{DARK}" stroke-width="2.4"/>
  <text x="44" y="708" font-size="29" font-weight="800" fill="#B45309">Treatment 1: errpref</text>
  <line x1="40" y1="728" x2="766" y2="728" stroke="{DARK}" stroke-width="1.6" stroke-dasharray="6,5"/>
  <rect x="42" y="748" width="722" height="60" rx="10" fill="{WHITE}" stroke="#C2591A" stroke-width="2.2"/>
  <text x="403" y="788" text-anchor="middle" font-size="27" font-weight="700" fill="{DARK}">Synthetic slots  →  OOF greedy error prefixes</text>
  <text x="44" y="852" font-size="26.5" font-weight="500" fill="{DARK}">•  Keeps 21,040 examples &amp; 6,000 suff. positives</text>
  <text x="44" y="897" font-size="26.5" font-weight="800" fill="{RED_CALL}">•  Shifts gain positives: 10,520 → 8,670–8,684</text>

  <!-- Right card: Treatment 2: perm -->
  <rect x="812" y="656" width="770" height="272" rx="14" fill="#EDF8F1" stroke="{DARK}" stroke-width="2.4"/>
  <text x="838" y="708" font-size="29" font-weight="800" fill="#1B5E20">Treatment 2: perm</text>
  <line x1="834" y1="728" x2="1560" y2="728" stroke="{DARK}" stroke-width="1.6" stroke-dasharray="6,5"/>
  <rect x="836" y="748" width="722" height="60" rx="10" fill="{WHITE}" stroke="#2E7D32" stroke-width="2.2"/>
  <text x="1197" y="788" text-anchor="middle" font-size="27" font-weight="700" fill="{DARK}">For |S<tspan dy="5" font-size="19">t</tspan><tspan dy="-5">| ≥ 2:   [s</tspan><tspan dy="5" font-size="19">1</tspan><tspan dy="-5">, …, s</tspan><tspan dy="5" font-size="19">t</tspan><tspan dy="-5">]  ↔  π([s</tspan><tspan dy="5" font-size="19">1</tspan><tspan dy="-5">, …, s</tspan><tspan dy="5" font-size="19">t</tspan><tspan dy="-5">])</tspan></text>
  <text x="838" y="852" font-size="26.5" font-weight="500" fill="{DARK}">•  Blended suff. BCE + λ<tspan dy="5" font-size="19">perm</tspan><tspan dy="-5"> MSE(a, a</tspan><tspan dy="5" font-size="19">π</tspan><tspan dy="-5">)</tspan></text>
  <text x="838" y="897" font-size="26.5" font-weight="800" fill="#1B5E20">•  Consistency MSE on suff. head ONLY (orig. gain)</text>
</svg>
"""


def write_and_render(items: list[tuple[Path, str]]) -> None:
    cleaned = []
    for svg_path, svg_text in items:
        clean_svg = "\n".join(line.rstrip() for line in svg_text.splitlines()) + "\n"
        svg_path.write_text(clean_svg, encoding="utf-8", newline="\n")
        print(f"WROTE {svg_path.name}")
        cleaned.append((svg_path, clean_svg))

    try:
        from PIL import Image
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise SystemExit(
            "SVGs updated; PNG rendering skipped because Playwright or Pillow is not installed "
            "(pre-rendered 350-DPI PNGs are already bundled in assets/figures/)."
        ) from exc

    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome")
        except Exception:
            browser = p.chromium.launch(channel="msedge")
        page = browser.new_page(viewport={"width": 1600, "height": 950}, device_scale_factor=2.5)
        for svg_path, clean_svg in cleaned:
            vb = clean_svg.split('viewBox="')[1].split('"')[0].split()
            vw, vh = int(float(vb[2])), int(float(vb[3]))
            html = (
                "<!DOCTYPE html><html><head><meta charset='utf-8'>"
                "<style>html,body{margin:0;padding:0;background:#fff;overflow:hidden;}"
                f"svg{{display:block;width:{vw}px;height:{vh}px;}}</style></head>"
                f"<body>{clean_svg}</body></html>"
            )
            page.set_viewport_size({"width": vw, "height": vh})
            page.set_content(html, wait_until="load")
            tmp_png = svg_path.with_suffix(".tmp.png")
            page.screenshot(path=str(tmp_png), clip={"x": 0, "y": 0, "width": vw, "height": vh})
            im = Image.open(tmp_png).convert("RGB")
            target_h_px = round(TARGET_W_PX * vh / vw)
            im = im.resize((TARGET_W_PX, target_h_px), Image.Resampling.LANCZOS)
            out_png = svg_path.with_suffix(".png")
            im.save(out_png, format="PNG", dpi=(TARGET_DPI, TARGET_DPI), optimize=True)
            tmp_png.unlink(missing_ok=True)
            print(f"WROTE {out_png.name} ({im.size[0]}x{im.size[1]}, {out_png.stat().st_size} bytes)")
        browser.close()


if __name__ == "__main__":
    write_and_render([
        (FIG / "fig_teaser_problem.svg", build_study_teaser_svg()),
        (FIG / "fig_study_overview.svg", build_study_overview_svg()),
        (FIG / "fig_supervision_regimes.svg", build_study_supervision_svg()),
    ])
