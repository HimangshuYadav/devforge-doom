"""Generate the 2-page A4 Project Brief (Project_Brief.pdf) - redesigned layout.

All numbers come from the verified repo data in the previous build_brief.py.
Drop this file into docs/ and run:  python docs/build_brief.py
"""
from __future__ import annotations
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.graphics.shapes import Drawing, Group, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (HRFlowable, Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

DOCS_DIR = Path(__file__).resolve().parent
CHART_DIR = Path("/tmp/brief_charts")
OUT_PDF = DOCS_DIR / "Project_Brief.pdf"
REPO = "github.com/HimangshuYadav/devforge-doom"

# ---------------------------------------------------------------- palette
NAVY = colors.HexColor("#0F1B33"); SLATE = colors.HexColor("#2B3A55")
TEAL = colors.HexColor("#1D6F72"); ACCENT = colors.HexColor("#C84B31")
LIGHT = colors.HexColor("#F3F6FA"); TEAL_BG = colors.HexColor("#E6F2F2")
RED_BG = colors.HexColor("#FBEDEA"); BORDER = colors.HexColor("#CBD5E1")
TEXT = colors.HexColor("#1E293B"); MUTED = colors.HexColor("#64748B")
W = 539  # usable width in pt (A4 minus 28pt margins)

# ---------------------------------------------------------------- fonts
def _register_fonts():
    cands = [
        ("/usr/share/fonts/truetype/liberation/LiberationSans-%s.ttf", ["Regular", "Bold", "Italic", "BoldItalic"]),
        ("/System/Library/Fonts/Supplemental/Arial%s.ttf", ["", " Bold", " Italic", " Bold Italic"]),
        ("/Library/Fonts/Arial%s.ttf", ["", " Bold", " Italic", " Bold Italic"]),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf", ["", "-Bold", "-Oblique", "-BoldOblique"]),
    ]
    for pat, suf in cands:
        files = [pat % s for s in suf]
        if all(os.path.exists(f) for f in files):
            for name, f in zip(["BF", "BF-B", "BF-I", "BF-BI"], files):
                pdfmetrics.registerFont(TTFont(name, f))
            pdfmetrics.registerFontFamily("BF", normal="BF", bold="BF-B", italic="BF-I", boldItalic="BF-BI")
            return "BF", "BF-B", "BF-I", True
    return "Helvetica", "Helvetica-Bold", "Helvetica-Oblique", False

F, FB, FI, UNICODE = _register_fonts()
ARW = "\u2192" if UNICODE else "->"

# ---------------------------------------------------------------- styles
def ps(name, **kw):
    base = dict(fontName=F, fontSize=8.5, leading=10.9, textColor=TEXT)
    base.update(kw)
    return ParagraphStyle(name, **base)

S_BODY = ps("body", spaceAfter=3)
S_BUL = ps("bul", leftIndent=8, firstLineIndent=-8, spaceAfter=2.4)
S_CT = ps("ct", fontName=FB, fontSize=8.6, leading=10.6, textColor=NAVY, spaceAfter=1.5)
S_CB = ps("cb", fontSize=7.9, leading=10.0)
S_CELL = ps("cell", fontSize=7.4, leading=9.2)
S_CELLB = ps("cellb", fontName=FB, fontSize=7.4, leading=9.2, textColor=NAVY)
S_CELLR = ps("cellr", fontSize=7.4, leading=9.2, alignment=2)
S_CAP = ps("cap", fontName=FI, fontSize=6.8, leading=8.4, textColor=MUTED)
S_SEC = ps("sec", fontName=FB, fontSize=11, leading=13.5, textColor=NAVY)
S_STAGE = ps("stage", fontSize=6.8, leading=8.3, alignment=TA_CENTER, textColor=NAVY)
S_FOOT = ps("foot", fontSize=6.6, leading=8.2, textColor=MUTED)

def P(t, s=S_BODY): return Paragraph(t, s)
def BUL(t): return Paragraph("\u2022&nbsp;" + t, S_BUL)

def sec(num, title):
    return [Spacer(1, 5),
            Paragraph(f'<font color="#C84B31">{num}</font>&nbsp;&nbsp;{title}', S_SEC),
            HRFlowable(width="100%", thickness=0.8, color=BORDER, spaceBefore=1.5, spaceAfter=4)]

def card(title, body, w=None, accent=TEAL, bg=LIGHT):
    """A card spec; rendered by row_of so cards in one row share the same height."""
    return (title, body, accent, bg)

def row_of(cells, widths, gap):
    data, cw, st = [], [], [("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 0),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]
    for i, (c, w) in enumerate(zip(cells, widths)):
        if i: data.append(""); cw.append(gap)
        col = len(data)
        if isinstance(c, tuple):
            title, body, accent, bg = c
            data.append([P(title, S_CT), P(body, S_CB)])
            st += [("BACKGROUND", (col, 0), (col, 0), bg), ("LINEABOVE", (col, 0), (col, 0), 2.2, accent),
                   ("LEFTPADDING", (col, 0), (col, 0), 6), ("RIGHTPADDING", (col, 0), (col, 0), 6),
                   ("TOPPADDING", (col, 0), (col, 0), 4), ("BOTTOMPADDING", (col, 0), (col, 0), 5)]
        else:
            data.append(c)
        cw.append(w)
    t = Table([data], colWidths=cw)
    t.setStyle(TableStyle(st))
    return t

def grid_table(rows, widths, highlight=None, zebra=True):
    t = Table(rows, colWidths=widths)
    st = [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
          ("LINEBELOW", (0, 0), (-1, -1), 0.4, BORDER), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2.4), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.4),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
    if zebra:
        for i in range(2, len(rows), 2): st.append(("BACKGROUND", (0, i), (-1, i), LIGHT))
    if highlight is not None: st.append(("BACKGROUND", (0, highlight), (-1, highlight), TEAL_BG))
    t.setStyle(TableStyle(st))
    return t

def H(t, right=False):
    return Paragraph(f'<font color="#FFFFFF"><b>{t}</b></font>', ps("h", fontSize=7.4, leading=9.2, alignment=2 if right else 0))

# ---------------------------------------------------------------- charts
def build_charts():
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 5.4, "axes.edgecolor": "#94A3B8", "axes.linewidth": 0.6,
                         "xtick.major.size": 2, "ytick.major.size": 2, "axes.spines.top": False,
                         "axes.spines.right": False})
    size = (175 / 72, 118 / 72)

    # Fig 1: learning curve
    phases = [("P1", 8.80), ("P2", 18.13), ("P3", 26.65), ("P4", 90.39), ("P5", 129.59), ("P6", 147.75),
              ("P9", 160.22), ("P12", 178.35), ("P14", 185.45), ("P16", 202.61), ("P19", 210.59), ("P21", 234.34)]
    lab, sc = zip(*phases); x = np.arange(len(lab))
    fig, ax = plt.subplots(figsize=size, dpi=300)
    ax.plot(x, sc, marker="o", color="#1D6F72", lw=1.5, ms=2.8)
    ax.fill_between(x, sc, color="#1D6F72", alpha=0.12)
    ax.scatter([x[-1]], [sc[-1]], color="#C84B31", s=16, zorder=5)
    ax.annotate(f"{sc[-1]:.2f}", (x[-1], sc[-1]), xytext=(-14, 4), textcoords="offset points",
                fontsize=6, fontweight="bold", color="#C84B31")
    ax.annotate("Factored head\n+ BFS shaping (P5)", (x[4], sc[4]), xytext=(-34, 20), textcoords="offset points",
                fontsize=4.8, color="#334155", arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.5))
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=4.6)
    ax.set_ylim(0, 265); ax.set_ylabel("Held-out composite", fontsize=5.2)
    ax.grid(axis="y", ls="--", alpha=0.35, lw=0.4)
    fig.tight_layout(pad=0.3); c1 = CHART_DIR / "learning_curve.png"; fig.savefig(c1, dpi=300); plt.close(fig)

    # Fig 2: phase-2 ablation
    labs = ["Composite", "T2 cells", "T2 damage\n(lower = better)"]
    ng, gr = [11.94, 15.8, 79.8], [18.13, 20.0, 51.5]
    xa = np.arange(3); w = 0.36
    fig, ax = plt.subplots(figsize=size, dpi=300)
    b1 = ax.bar(xa - w / 2, ng, w, label="No grid / no RND", color="#94A3B8")
    b2 = ax.bar(xa + w / 2, gr, w, label="Grid + RND", color="#1D6F72")
    for bars in (b1, b2):
        for r in bars: ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.2, f"{r.get_height():g}",
                               ha="center", fontsize=4.6, color="#334155")
    ax.set_xticks(xa); ax.set_xticklabels(labs, fontsize=4.8); ax.set_ylim(0, 100)
    ax.legend(fontsize=4.8, frameon=False, loc="upper left")
    ax.grid(axis="y", ls="--", alpha=0.35, lw=0.4)
    fig.tight_layout(pad=0.3); c2 = CHART_DIR / "ablation.png"; fig.savefig(c2, dpi=300); plt.close(fig)

    # Fig 3: exit rate by tier
    tiers = ["Overall\nn=75", "T1\nn=20", "T2\nn=20", "T3\nn=20", "T4\nn=15"]
    p14 = [60.0, 90.0, 70.0, 55.0, 13.3]; p19 = [64.0, 85.0, 70.0, 70.0, 20.0]; p21 = [70.7, 85.0, 85.0, 85.0, 13.3]
    xb = np.arange(5); w2 = 0.26
    fig, ax = plt.subplots(figsize=size, dpi=300)
    ax.bar(xb - w2, p14, w2, label="P14", color="#94A3B8")
    ax.bar(xb, p19, w2, label="P19", color="#2B3A55")
    b3 = ax.bar(xb + w2, p21, w2, label="P21 (submitted)", color="#C84B31")
    for r in b3: ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.5, f"{r.get_height():g}",
                         ha="center", fontsize=4.4, color="#C84B31", fontweight="bold")
    ax.set_xticks(xb); ax.set_xticklabels(tiers, fontsize=4.6); ax.set_ylim(0, 118)
    ax.set_ylabel("Exit rate (%)", fontsize=5.2)
    ax.legend(fontsize=4.6, frameon=False, loc="upper center", ncol=3, columnspacing=0.8, handlelength=1)
    ax.grid(axis="y", ls="--", alpha=0.35, lw=0.4)
    fig.tight_layout(pad=0.3); c3 = CHART_DIR / "exit_by_tier.png"; fig.savefig(c3, dpi=300); plt.close(fig)
    return c1, c2, c3

# ---------------------------------------------------------------- architecture diagram
def arch_diagram():
    d = Drawing(W, 176)
    d.hAlign = "CENTER"
    def box(x, y, w, h, t1, t2="", fill=LIGHT, stroke=SLATE, tc=TEXT, fs=6.9):
        d.add(Rect(x, y, w, h, rx=3, ry=3, fillColor=fill, strokeColor=stroke, strokeWidth=0.9))
        if t2:
            d.add(String(x + w / 2, y + h / 2 + 2.2, t1, textAnchor="middle", fontName=FB, fontSize=fs, fillColor=tc))
            d.add(String(x + w / 2, y + h / 2 - 6.6, t2, textAnchor="middle", fontName=F, fontSize=fs - 1.1, fillColor=tc))
        else:
            d.add(String(x + w / 2, y + h / 2 - 2.5, t1, textAnchor="middle", fontName=FB, fontSize=fs, fillColor=tc))
    def arrow(x1, y1, x2, y2, col=SLATE):
        d.add(Line(x1, y1, x2, y2, strokeColor=col, strokeWidth=0.9))
        d.add(Polygon([x2, y2, x2 - 4, y2 + 2.2, x2 - 4, y2 - 2.2], fillColor=col, strokeColor=col))
    for x, t in [(52, "OBSERVATION"), (172, "ENCODERS"), (270, "FUSION"), (356, "MEMORY CORE"), (481, "OUTPUT HEADS")]:
        d.add(String(x, 166, t, textAnchor="middle", fontName=FB, fontSize=6, fillColor=MUTED))
    ys = [128, 94, 60, 26]
    ins = [("Rays", "64 x 8: dist + hit type"), ("Vitals + prev action", "17 + 9"),
           ("Visible entities", "32 x 5 + type emb + mask"), ("Ego-grid state", "6 x 32 x 32, carried")]
    encs = [("RayEncoder", "circular Conv1d x4 | 96,592"), ("VitalsEncoder", "MLP + LN | 6,144"),
            ("EntityEncoder", "2-head masked attn | 14,274"), ("SpatialGridMemory", "warp + splat + Conv2d | 47,728")]
    dims = ["128-d", "64-d", "64-d", "64-d"]
    for i, y in enumerate(ys):
        col = ACCENT if i == 3 else TEAL
        box(0, y, 104, 28, *ins[i], fill=colors.white, stroke=col)
        arrow(104, y + 14, 120, y + 14)
        box(120, y, 124, 28, *encs[i], fill=colors.HexColor("#E6F2F2") if i < 3 else RED_BG, stroke=col)
        arrow(246, y + 14, 258, y + 14)
        d.add(String(244, y + 17, dims[i], textAnchor="end", fontName=F, fontSize=5.2, fillColor=MUTED))
    d.add(Rect(258, 26, 24, 130, rx=3, ry=3, fillColor=NAVY, strokeColor=NAVY))
    g = Group(String(0, 0, "concat  320-d", textAnchor="middle", fontName=FB, fontSize=6.6, fillColor=colors.white),
              transform=(0, 1, -1, 0, 274, 91))
    d.add(g)
    arrow(282, 91, 312, 91)
    d.add(Rect(312, 56, 88, 70, rx=3, ry=3, fillColor=NAVY, strokeColor=NAVY))
    d.add(String(356, 108, "GRU", textAnchor="middle", fontName=FB, fontSize=9, fillColor=colors.white))
    for txt, yy in [("320 to 256", 93), ("443,904 params", 81), ("reset() per map", 69)]:
        d.add(String(356, yy, txt, textAnchor="middle", fontName=F, fontSize=6, fillColor=colors.white))
    # recurrent loop
    d.add(Line(330, 126, 330, 138, strokeColor=SLATE, strokeWidth=0.8)); d.add(Line(330, 138, 382, 138, strokeColor=SLATE, strokeWidth=0.8))
    arrow(382, 138, 382, 127.5); d.add(Polygon([382, 126, 380, 130, 384, 130], fillColor=SLATE, strokeColor=SLATE))
    d.add(String(356, 141, "h(t-1)", textAnchor="middle", fontName=FI, fontSize=5.6, fillColor=MUTED))
    heads = [(120, "Policy", "12 logits: move / strafe / turn + 3 buttons"), (76, "Value V(s)", "33,025 params | GAE critic"),
             (32, "Aux head", "key / locked-door seen | 16,578")]
    for y, t1, t2 in heads:
        d.add(Line(400, 91, 416, y + 15, strokeColor=SLATE, strokeWidth=0.9)); arrow(416, y + 15, 424, y + 15)
        box(424, y, 115, 30, t1, t2, fill=colors.white, stroke=NAVY, fs=7)
    d.add(Rect(120, 4, 6, 6, fillColor=ACCENT, strokeColor=ACCENT))
    d.add(String(130, 4.5, "Training only: RND novelty on the 320-d features + unique-cell count bonus (not used at inference).",
                 fontName=FI, fontSize=6.2, fillColor=ACCENT))
    return d

# ---------------------------------------------------------------- page decorations
def decorate(c, doc):
    c.saveState()
    c.setStrokeColor(BORDER); c.setLineWidth(0.5); c.line(28, 24, A4[0] - 28, 24)
    c.setFont(F, 6.6); c.setFillColor(MUTED)
    c.drawString(28, 14, f"Matrix  |  DevForge Track 1: Can It Play DOOM?  |  {REPO}")
    c.drawRightString(A4[0] - 28, 14, f"Page {doc.page} of 2")
    c.restoreState()

# ---------------------------------------------------------------- document
def build_pdf():
    c1, c2, c3 = build_charts()
    doc = SimpleDocTemplate(str(OUT_PDF), pagesize=A4, leftMargin=28, rightMargin=28, topMargin=22,
                            bottomMargin=30, title="Matrix Project Brief", author="Himangshu Yadav")
    s = []

    # ---- header banner + KPI strip
    ban = Table([[Paragraph("Matrix", ps("t", fontName=FB, fontSize=20, leading=23, textColor=colors.white))],
                 [Paragraph("Egocentric spatial-memory deep RL for zero-shot DOOM", ps("t2", fontSize=10.5, leading=13, textColor=colors.HexColor("#E2E8F0")))],
                 [Paragraph(f'DevForge "Can It Play DOOM?" (Yugaantar 2026) &nbsp;|&nbsp; Himangshu Yadav, Mirai School of Technology &nbsp;|&nbsp; {REPO}',
                            ps("t3", fontSize=7.4, leading=9.5, textColor=colors.HexColor("#94A3B8")))]], colWidths=[W])
    ban.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), NAVY), ("LEFTPADDING", (0, 0), (-1, -1), 12),
                             ("TOPPADDING", (0, 0), (0, 0), 10), ("BOTTOMPADDING", (0, 0), (0, 0), 0),
                             ("TOPPADDING", (0, 1), (0, 2), 1), ("BOTTOMPADDING", (0, 2), (0, 2), 8),
                             ("LINEBELOW", (0, -1), (-1, -1), 2.5, ACCENT)]))
    s.append(ban)
    kp = [("692,689", "parameters"), ("0.69 ms", "mean decision, 1 CPU thread"), ("70.7%", "exit rate, 75 held-out maps"),
          ("5.26 M", "env steps, M2 CPU only"), ("3.0 MB", "repo size (weights via LFS)")]
    kv = [[Paragraph(f'<font name="{FB}" size="15" color="#0F1B33">{v}</font><br/><font size="6.6" color="#64748B">{l}</font>',
                     ps("k", fontSize=6.6, leading=14, alignment=TA_CENTER)) for v, l in kp]]
    kt = Table(kv, colWidths=[W / 5] * 5)
    kt.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIGHT), ("LINEAFTER", (0, 0), (-2, -1), 0.5, BORDER),
                            ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                            ("BOX", (0, 0), (-1, -1), 0.5, BORDER)]))
    s.append(kt)

    # ---- 01 overview
    s += sec("01", "Project overview and unique selling proposition")
    s.append(P("Matrix is a compact, fully neural recurrent policy written from scratch in PyTorch. It acts only on the official "
               "ego-centric observation (rays, vitals, visible entities) and carries its own learned spatial memory, so it can remember where a "
               "door, keycard or locked door was seen without any global coordinates. It fits the evaluation budget with a wide margin "
               "(1 CPU thread, &lt;40 ms per decision, 2 GB VRAM, 8 GB RAM)."))
    cw = (W - 16) / 3
    s.append(row_of([
        card("Geometry-invariant sensing", "Structured 360&deg; rays, normalized vitals + previous action, and 2-head attention over visible entities "
             "replace raw pixels. The model stays at 692,689 parameters and trains at 213-370 steps/s on CPU.", cw),
        card("Kinematic grid memory", "A 6x32x32 egocentric grid is warped each step by ego-motion (bilinear grid_sample), so walls, doors, locked "
             "doors, items and enemies persist through turns and backtracking, even when occluded.", cw, accent=ACCENT),
        card("Factored action head", "Move (3), strafe (3) and turn (3) categorical axes plus 3 Bernoulli buttons (attack, use, next weapon) "
             "avoid contradictory key presses while keeping inference sub-millisecond.", cw, accent=SLATE)], [cw] * 3, 8))

    # ---- 02 architecture
    s += sec("02", "Neural architecture (models/raymem.py, 692,689 parameters)")
    s.append(arch_diagram())
    s.append(Spacer(1, 3))
    s.append(P("Fig. 1  Matrix data flow. Parameter counts are read from models/raymem.py. Depth CNN is omitted (use_depth=False) to avoid buffer-rendering overhead.", S_CAP))
    s.append(Spacer(1, 3))
    rows = [[H("Module"), H("Input tensors"), H("Layer design"), H("Output"), H("Params", True)],
            [P("RayEncoder", S_CELLB), P("dist (64), hit_type (64)", S_CELL), P("4-layer circular Conv1d + LN + SiLU", S_CELL), P("128-d", S_CELL), P("96,592", S_CELLR)],
            [P("VitalsEncoder", S_CELLB), P("vitals (17) + prev_act (9)", S_CELL), P("Fixed-scale norm + 2-layer MLP + LN", S_CELL), P("64-d", S_CELL), P("6,144", S_CELLR)],
            [P("EntityEncoder", S_CELLB), P("feats (32,5), type (32), mask", S_CELL), P("16-d embedding + MLP + 2-head masked attention", S_CELL), P("64-d", S_CELL), P("14,274", S_CELLR)],
            [P("SpatialGridMemory", S_CELLB), P("grid (6,32,32) + rays/entities", S_CELL), P("Bilinear warp + splat + 3-layer Conv2d", S_CELL), P("64-d", S_CELL), P("47,728", S_CELLR)],
            [P("GRU core", S_CELLB), P("concat(128+64+64+64)", S_CELL), P("Single-layer nn.GRU(320, 256)", S_CELL), P("256-d", S_CELL), P("443,904", S_CELLR)],
            [P("Policy / Value / Aux", S_CELLB), P("GRU hidden h (256-d)", S_CELL), P("2-layer MLPs (12 factored / 1 / 2)", S_CELL), P("12 / 1 / 2", S_CELL), P("84,047", S_CELLR)],
            [P("<b>Total</b>", S_CELL), "", "", "", P("<b>692,689</b>", S_CELLR)]]
    s.append(grid_table(rows, [100, 128, 175, 55, 81]))

    # ---- 03 spatial memory
    s += sec("03", "Spatial memory design and per-map reset")
    steps = [("1  Warp", f"Prior grid warped with F.grid_sample using ego-frame velocity (vitals[14:16] x 4) and the ViZDoom turn step (14.0625&deg; = 0.2454 rad)."),
             ("2  Carve / clear", "Free-space rays carve the free channel and clear door, locked-door and item cells once a door opens or an item is picked up."),
             ("3  Splat", "Ray endpoints and in-FOV entities are written into their channels."),
             ("4  Decay", "Persistence decay per channel: locked doors 0.9995, walls 0.999, enemies 0.65.")]
    sw = (W - 3 * 6) / 4
    st_cells = [card(t, b, sw, accent=ACCENT if i == 0 else TEAL) for i, (t, b) in enumerate(steps)]
    s.append(row_of(st_cells, [sw] * 4, 6))
    s.append(Spacer(1, 4))
    chips = [("0 free / visited", "#E6F2F2"), ("1 wall", "#E2E8F0"), ("2 door", "#FEF3C7"), ("3 locked door", "#FBEDEA"),
             ("4 item / key", "#E0ECFB"), ("5 enemy", "#F8D7D0")]
    ct = Table([[P(t, ps("chip", fontSize=7, leading=8.6, alignment=TA_CENTER)) for t, _ in chips]], colWidths=[W / 6] * 6)
    ct.setStyle(TableStyle([("BACKGROUND", (i, 0), (i, 0), colors.HexColor(c)) for i, (_, c) in enumerate(chips)] +
                           [("LINEAFTER", (0, 0), (-2, -1), 1.5, colors.white), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    s.append(ct)
    s.append(Spacer(1, 3))
    s.append(P("<b>Grid:</b> 6 channels at 80.0 map units per cell (2560 x 2560 map units of coverage). "
               "<b>Reset:</b> <font face='Courier'>DoomAgent.reset()</font> zeroes the GRU hidden state, <font face='Courier'>prev_action</font> "
               "and the whole 6x32x32 grid before every map, so no state leaks between maps."))

    s.append(PageBreak())

    # ---- 04 training
    s += sec("04", "Training, exploration and curriculum pipeline")
    stages = ["<b>S1</b><br/>Combat<br/>auto-open doors", "<b>S2</b><br/>Multi-room", "<b>S3</b><br/>Keycards",
              "<b>S4</b><br/>Gauntlet +<br/>Freedoom2 MAP01-03", "<b>S5</b><br/>Keycard<br/>gauntlet", "<b>S6</b><br/>55% T4<br/>seq = 64", "<b>S7</b><br/>70% T4<br/>seq = 64"]
    a, b = np.array([0xD5, 0xEC, 0xEC]) / 255, np.array([0xF3, 0xC9, 0xBF]) / 255
    sc = Table([[P(t, S_STAGE) for t in stages]], colWidths=[W / 7] * 7)
    sc.setStyle(TableStyle([("BACKGROUND", (i, 0), (i, 0), colors.Color(*(a + (b - a) * i / 6))) for i in range(7)] +
                           [("LINEAFTER", (0, 0), (-2, -1), 2, colors.white), ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                            ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    s.append(sc)
    s.append(P(f"7-stage curriculum {ARW} 5,261,312 env steps on an Apple M2 (8 cores, 16 GB RAM, CPU only, 8 workers). 16 procedural UDMF maps per tier with tick caps matching "
               "evaluation (1400 / 2100 / 2800 / 3500). 16 held-out maps (seed_offset = 90000) were never trained on and score each checkpoint.", S_CAP))
    left = [BUL("<b>Custom recurrent PPO (training/ppo.py):</b> written from scratch. GAE (gamma 0.99, lambda 0.95), clip 0.2, 4 epochs x 4 minibatches over "
                "32-64-step sequences with stored GRU states and done masks, grad clip 0.5, aux BCE loss (24-step key / locked-door memory), AdamW (lr 3e-4 down to 8e-5 in late polish)."),
            BUL("<b>Dual exploration:</b> Random Network Distillation (RNDModule on the 320-d features, Welford-normalized) plus an episodic 64x64 unique-cell count bonus "
                "(full bonus up to 50 cells while searching for keys on T3/T4, 0.3x past saturation)."),
            BUL("<b>Training-only guidance:</b> BFS subgoal shaping (compute_subgoal_bfs) steers an unkeyed agent to a key, then to the locked door / exit. "
                "It is a reward signal only: it is not part of the agent or its inputs, and the agent decides purely from trained neural parameters.")]
    rw = [[H("Reward event"), H("Value")],
          [P("Exit", S_CELL), P("+20.0 + 5.0 x rem_frac", S_CELL)],
          [P("Keycard / locked door / door", S_CELL), P("+8.0 / +6.0 / +1.0", S_CELL)],
          [P("Kill / death", S_CELL), P("+1.5 / -10.0", S_CELL)],
          [P("Damage taken", S_CELL), P("-0.05 per hp (-0.08 below 40 HP)", S_CELL)],
          [P("Medkit heal / armor", S_CELL), P("+0.10 to +0.25 per hp / +0.05 per pt", S_CELL)],
          [P("USE spam", S_CELL), P("-0.04 / -0.08", S_CELL)],
          [P("Blind fire / unkeyed gate push", S_CELL), P("-0.03 / -0.05", S_CELL)],
          [P("Idle", S_CELL), P("-0.04 (180&deg; turn-arounds up to 14 steps exempt)", S_CELL)],
          [P("BFS subgoal (training only)", S_CELL), P("weight 0.40 to 0.65; 2.5x within 3 cells", S_CELL)]]
    rwt = grid_table(rw, [100, 141])
    s.append(Spacer(1, 3))
    s.append(row_of([left, rwt], [290, 241], 8))

    # ---- 05 implementation
    s += sec("05", "Implementation and submission")
    hw = (W - 8) / 2
    s.append(row_of([
        card("Self-contained inference (submission/agent.py)",
             "<font face='Courier'>DoomAgent</font> loads <font face='Courier'>submission/weights/raymem.pt</font> (Phase 21 best.pt, step 120,832, Git LFS e6d0fc1d02), "
             "pins <font face='Courier'>torch.set_num_threads(1)</font>, imports only <font face='Courier'>models.raymem</font> (no training/ imports) and samples at temperature 0.25. "
             "Decisions come only from trained neural parameters: no rule trees, A* or atan2 aimbots in the agent.", hw),
        card("Validation and tests",
             "<font face='Courier'>validate.py</font> <b>PASSED</b>: 3.0 MB repo, no extra packages in submission/requirements.txt, 0.6 s init, 44-step exit on "
             "two_rooms.wad:MAP01, p50 1.1 ms, p99 2.6 ms. <font face='Courier'>pytest tests/test_env.py tests/test_raymem.py</font>: <b>22 passed</b>.", hw, accent=SLATE)],
        [hw, hw], 8))

    # ---- 06 outcomes
    s += sec("06", "Key outcomes, latency and ablation")
    R = lambda *c: [P(x, S_CELL) for x in c]
    res = [[H("Benchmark"), H("Scope"), H("Verified metrics")],
           R("validate.py", "two_rooms.wad:MAP01", f"PASSED | 44-step exit | 0.6 s init | p50 1.1 ms | p99 2.6 ms | 3.0 MB"),
           R("1-CPU latency", "500 steps, 1 thread", "0.69 ms mean | 0.68 p50 | 0.79 p95 | 0.94 p99 | 692,689 params"),
           R("training.eval, t = 0.85", "16 held-out maps (T1-T4)", "T1 75% | T2 75% | T3 50% (0.75 keys, 0.50 ldoors) | T4 0% (0.75 keys, 7.25 kills)"),
           R("<b>75-map benchmark, t = 0.25 (submitted)</b>", "5 seeds x 15 maps, P21", "<b>70.7% exit overall (53/75)</b> | T1 85% | T2 85% | T3 85% | T4 13.3% | 10 deaths / 12 timeouts"),
           R("Phase 2 ablation", "80k steps, grid + RND on vs off", f"Composite 11.94 {ARW} 18.13 (+51.8%) | T2 cells 15.8 {ARW} 20.0 | T2 damage 79.8 {ARW} 51.5 (lower is better)")]
    s.append(grid_table(res, [118, 118, 303], highlight=4))
    s.append(P("Held-out maps come from our own procedural generator (never used in training) and act as validation, not the organizers' hidden suite. "
               "t = sampling temperature; the submitted agent uses 0.25. Tier episode counts: 20 / 20 / 20 / 15.", S_CAP))
    s.append(Spacer(1, 3))
    iw = 175
    imgs = Table([[Image(str(c1), iw, 118), "", Image(str(c2), iw, 118), "", Image(str(c3), iw, 118)],
                  [P("Fig. 2  Best held-out composite per training phase (phases shown are those evaluated; spacing is not to scale).", S_CAP), "",
                   P("Fig. 3  Phase 2 ablation: grid memory and RND were toggled together, so gains are not attributable to either alone.", S_CAP), "",
                   P("Fig. 4  Exit rate on 75 held-out maps (5 seeds), temperature 0.25.", S_CAP)]],
                 colWidths=[iw, 7, iw, 7, iw])
    imgs.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                              ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    s.append(imgs)
    s.append(Spacer(1, 8))
    s.append(P("<b>Data sources:</b> models/raymem.py, submission/agent.py, training/envs.py, training/curriculum.py, training/ppo.py, training/mapgen.py, "
               "training/checkpoints/*/summary.json, NOTES.md, validate.py and training.eval outputs (2026-11-27).", S_FOOT))
    doc.build(s, onFirstPage=decorate, onLaterPages=decorate)
    print(f"Wrote {OUT_PDF}")

if __name__ == "__main__":
    build_pdf()
