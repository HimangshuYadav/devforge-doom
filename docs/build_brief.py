"""Generate the 2-page A4 Project Brief PDF (docs/Project_Brief.pdf) from verified repo data."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet

pt = 1.0  # ReportLab base unit is points
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

DOCS_DIR = Path(__file__).resolve().parent
CHART_DIR = Path("/tmp/brief_charts")
OUT_PDF = DOCS_DIR / "Project_Brief.pdf"

# Palette
NAVY = colors.HexColor("#14213D")
SLATE = colors.HexColor("#2B3A55")
ACCENT = colors.HexColor("#C84B31")
TEAL = colors.HexColor("#1D6F72")
LIGHT_BG = colors.HexColor("#F4F6F9")
BORDER = colors.HexColor("#CBD5E1")
TEXT = colors.HexColor("#1E293B")
MUTED = colors.HexColor("#475569")


def build_charts() -> tuple[Path, Path]:
    """Generate two 300-DPI charts strictly from logged summary.json and benchmark outputs."""
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#94A3B8", "axes.linewidth": 0.7})

    # Chart 1: Held-out composite progression across training phases
    phases = [
        ("P1", 8.80),
        ("P2", 18.13),
        ("P3", 26.65),
        ("P4", 90.39),
        ("P5", 129.59),
        ("P6", 147.75),
        ("P9", 160.22),
        ("P12", 178.35),
        ("P14", 185.45),
        ("P16", 202.61),
        ("P19", 210.59),
        ("P21", 234.34),
    ]
    labels, scores = zip(*phases)
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(5.1, 2.05), dpi=300)
    ax.plot(x, scores, marker="o", color="#1D6F72", linewidth=2.0, markersize=4.5)
    ax.fill_between(x, scores, color="#1D6F72", alpha=0.12)
    ax.scatter([x[-1]], [scores[-1]], color="#C84B31", s=36, zorder=5)
    ax.annotate(f"{scores[-1]:.2f}", (x[-1], scores[-1]), textcoords="offset points", xytext=(-18, 6),
                fontsize=7.5, fontweight="bold", color="#C84B31")
    ax.annotate("Factored +\nBFS (P5)", (x[4], scores[4]), textcoords="offset points", xytext=(-12, 8),
                fontsize=6.5, color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.3)
    ax.set_ylim(0, 265)
    ax.set_ylabel("Held-Out Composite", fontsize=7.5)
    ax.set_title("Learning Curve: Best Held-Out Composite Across Phases (16 Maps)", fontsize=8.5, fontweight="bold", pad=4)
    ax.grid(axis="y", linestyle="--", alpha=0.4, linewidth=0.5)
    fig.tight_layout(pad=0.4)
    c1 = CHART_DIR / "learning_curve.png"
    fig.savefig(c1, dpi=300)
    plt.close(fig)

    # Chart 2: Two subplots — Phase 2 ablation + 75-map unseen benchmark by tier
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.2, 2.05), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.45]})

    # Left: Phase 2 ablation (80k Stage 2)
    ab_labels = ["Composite", "T2 Cells", "T2 Dmg"]
    nogrid = [11.94, 15.8, 79.8]
    grid_rnd = [18.13, 20.0, 51.5]
    xa = np.arange(len(ab_labels))
    w = 0.34
    ax1.bar(xa - w / 2, nogrid, w, label="No Grid/RND", color="#94A3B8")
    ax1.bar(xa + w / 2, grid_rnd, w, label="Grid+RND", color="#1D6F72")
    ax1.set_xticks(xa)
    ax1.set_xticklabels(ab_labels, fontsize=6.8)
    ax1.set_title("Phase 2 Ablation (Stage 2, 80k)", fontsize=7.8, fontweight="bold", pad=4)
    ax1.legend(fontsize=6.2, frameon=False, loc="upper left")
    ax1.grid(axis="y", linestyle="--", alpha=0.4, linewidth=0.5)

    # Right: 75-map (5-seed) unseen exit rate
    tiers = ["Overall", "T1", "T2", "T3", "T4"]
    p14 = [60.0, 90.0, 70.0, 55.0, 13.3]
    p19 = [64.0, 85.0, 70.0, 70.0, 20.0]
    p21 = [70.7, 85.0, 85.0, 85.0, 13.3]
    xb = np.arange(len(tiers))
    w2 = 0.26
    ax2.bar(xb - w2, p14, w2, label="P14 (t=0.25)", color="#94A3B8")
    ax2.bar(xb, p19, w2, label="P19 (t=0.25)", color="#2B3A55")
    ax2.bar(xb + w2, p21, w2, label="P21 (t=0.25)", color="#C84B31")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(tiers, fontsize=7.0)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Exit Rate (%)", fontsize=7.2)
    ax2.set_title("75-Map Unseen Benchmark (5 Seeds)", fontsize=7.8, fontweight="bold", pad=4)
    ax2.legend(fontsize=6.0, frameon=False, loc="upper right")
    ax2.grid(axis="y", linestyle="--", alpha=0.4, linewidth=0.5)

    fig.tight_layout(pad=0.45)
    c2 = CHART_DIR / "ablation_and_75map.png"
    fig.savefig(c2, dpi=300)
    plt.close(fig)
    return c1, c2


def build_arch_diagram() -> Drawing:
    """Clean vector diagram of RayMem-Net (535 x 118 pt)."""
    d = Drawing(535, 118)

    def box(x, y, w, h, title, sub, fill, stroke=SLATE, tcol=colors.white):
        d.add(Rect(x, y, w, h, rx=3, ry=3, fillColor=fill, strokeColor=stroke, strokeWidth=0.8))
        d.add(String(x + w / 2, y + h - 10.5, title, textAnchor="middle", fontName="Helvetica-Bold", fontSize=6.8, fillColor=tcol))
        if sub:
            d.add(String(x + w / 2, y + 4.5, sub, textAnchor="middle", fontName="Helvetica", fontSize=5.8, fillColor=tcol))

    def arrow(x1, y1, x2, y2):
        d.add(Line(x1, y1, x2, y2, strokeColor=SLATE, strokeWidth=0.9))
        d.add(Polygon([x2, y2, x2 - 4, y2 + 2.2, x2 - 4, y2 - 2.2], fillColor=SLATE, strokeColor=SLATE))

    # Inputs + Encoders (4 rows)
    rows = [
        (92, "Rays (64x8)", "Circular 1D CNN -> 128-d", TEAL),
        (63, "Vitals(17)+Act(9)", "Scaled MLP+LN -> 64-d", TEAL),
        (34, "Entities (32x5+emb)", "2-Head Attn -> 64-d", TEAL),
        (5, "Grid (6x32x32)", "Warp+Splat CNN -> 64-d", ACCENT),
    ]
    for y, t, s, col in rows:
        box(2, y, 118, 22, t, s, LIGHT_BG, stroke=col, tcol=TEXT)
        arrow(120, y + 11, 148, y + 11)

    # Encoder blocks
    box(148, 92, 108, 22, "RayEncoder", "96,592 params | 128-d", TEAL)
    box(148, 63, 108, 22, "VitalsEncoder", "6,144 params | 64-d", TEAL)
    box(148, 34, 108, 22, "EntityEncoder", "14,274 params | 64-d", TEAL)
    box(148, 5, 108, 22, "SpatialGridMemory", "47,728 params | 64-d", ACCENT)

    # Fusion bar -> GRU
    d.add(Line(256, 103, 274, 59, strokeColor=SLATE, strokeWidth=0.9))
    d.add(Line(256, 74, 274, 59, strokeColor=SLATE, strokeWidth=0.9))
    d.add(Line(256, 45, 274, 59, strokeColor=SLATE, strokeWidth=0.9))
    d.add(Line(256, 16, 274, 59, strokeColor=SLATE, strokeWidth=0.9))
    arrow(274, 59, 288, 59)

    box(288, 39, 98, 40, "GRU(320 -> 256)", "443,904 params | reset()", NAVY)

    # 3 Output heads
    heads = [
        (84, "Policy Head (12 logits)", "Factored: Move/Strafe/Turn + 3 Bin", NAVY),
        (48, "Value Head V(s)", "33,025 params | GAE Critic", SLATE),
        (12, "Aux Head (2 logits)", "16,578 params | Key/Lock 24-step", SLATE),
    ]
    for y, t, s, col in heads:
        d.add(Line(386, 59, 404, y + 12, strokeColor=SLATE, strokeWidth=0.9))
        arrow(404, y + 12, 414, y + 12)
        box(414, y, 118, 24, t, s, col)

    return d


def build_pdf() -> None:
    c1, c2 = build_charts()

    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=26 * pt,
        rightMargin=26 * pt,
        topMargin=22 * pt,
        bottomMargin=20 * pt,
    )

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("Title", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=13.5, leading=16, textColor=colors.white)
    s_sub = ParagraphStyle("Sub", parent=styles["Normal"], fontName="Helvetica", fontSize=8.2, leading=10.5, textColor=colors.HexColor("#E2E8F0"))
    s_h1 = ParagraphStyle("H1", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=9.6, leading=11.5, textColor=NAVY, spaceBefore=5, spaceAfter=2.5)
    s_body = ParagraphStyle("Body", parent=styles["Normal"], fontName="Helvetica", fontSize=8.2, leading=10.4, textColor=TEXT, spaceAfter=2.5)
    s_bullet = ParagraphStyle("Bullet", parent=s_body, leftIndent=9, firstLineIndent=-6, spaceAfter=1.8)
    s_foot = ParagraphStyle("Foot", parent=styles["Normal"], fontName="Helvetica", fontSize=6.8, leading=8.5, textColor=MUTED)
    s_cell = ParagraphStyle("Cell", parent=styles["Normal"], fontName="Helvetica", fontSize=7.4, leading=9.2, textColor=TEXT)
    s_cell_b = ParagraphStyle("CellB", parent=s_cell, fontName="Helvetica-Bold")

    story = []

    # Header banner
    hdr = Table(
        [[Paragraph("RayMem-Net: Egocentric Spatial-Memory Deep RL for Zero-Shot DOOM", s_title)],
         [Paragraph("DevForge \"Can It Play DOOM?\" (Yugaantar 2026)  |  692,689 Params  |  0.70 ms 1-CPU  |  70.7% 75-Map Unseen  |  3.0 MB Git LFS", s_sub)]],
        colWidths=[543 * pt],
    )
    hdr.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (0, 0), 7),
        ("BOTTOMPADDING", (0, 1), (0, 1), 6),
    ]))
    story.append(hdr)
    story.append(Spacer(1, 5))

    # 1. Overview & USP
    story.append(Paragraph("1. Project Overview &amp; Unique Selling Proposition (USP)", s_h1))
    story.append(Paragraph(
        "Standard RL DOOM agents memorize screen textures or frame-level button sequences, failing zero-shot when wall layouts, "
        "doors, or keycard branches change. <b>RayMem-Net</b> is a pure neural recurrent policy built from scratch in PyTorch "
        "that generalizes across unseen multi-room DOOM levels under strict evaluation budgets (1 CPU thread, &lt;40 ms/step, 2 GB VRAM, 8 GB RAM):",
        s_body,
    ))
    story.append(Paragraph("&bull; <b>Geometry-Invariant Egocentric Sensing:</b> Consumes structured 360&deg; rays, normalized vitals + previous action, and 2-head attention-pooled visible entities instead of raw RGB/depth pixels—eliminating texture overfitting and enabling 213–370 SPS CPU training.", s_bullet))
    story.append(Paragraph("&bull; <b>Kinematic 6&times;32&times;32 SpatialGridMemory:</b> Integrates ego-motion via bilinear warping (2560&times;2560 map units) so locked doors, normal doors, walls, and items persist across turns and backtracking even when occluded.", s_bullet))
    story.append(Paragraph("&bull; <b>Factored Recurrent Action Head:</b> Separates Move (3), Strafe (3), and Turn (3) categorical axes from 3 Bernoulli buttons (ATTACK, USE, SELECT_NEXT_WEAPON), eliminating contradictory key presses while preserving sub-millisecond inference.", s_bullet))

    # 2. Neural Architecture
    story.append(Paragraph("2. Neural Architecture (models/raymem.py — 692,689 Parameters)", s_h1))
    story.append(build_arch_diagram())
    story.append(Spacer(1, 4))

    mod_rows = [
        [Paragraph("<b>Module</b>", s_cell_b), Paragraph("<b>Input Tensor(s)</b>", s_cell_b), Paragraph("<b>Layer Design</b>", s_cell_b), Paragraph("<b>Output</b>", s_cell_b), Paragraph("<b>Params</b>", s_cell_b)],
        [Paragraph("RayEncoder", s_cell), Paragraph("dist (64), hit_type (64)", s_cell), Paragraph("4-layer circular Conv1d + LN + SiLU", s_cell), Paragraph("128-d", s_cell), Paragraph("96,592", s_cell)],
        [Paragraph("VitalsEncoder", s_cell), Paragraph("vitals (17) + prev_act (9)", s_cell), Paragraph("Fixed-scale norm + 2-layer MLP + LN", s_cell), Paragraph("64-d", s_cell), Paragraph("6,144", s_cell)],
        [Paragraph("EntityEncoder", s_cell), Paragraph("feats (32,5), type (32), mask", s_cell), Paragraph("16-d emb + MLP + 2-head masked attn", s_cell), Paragraph("64-d", s_cell), Paragraph("14,274", s_cell)],
        [Paragraph("SpatialGridMemory", s_cell), Paragraph("grid (6,32,32) + rays/ents", s_cell), Paragraph("Bilinear warp + splat + 3-layer Conv2d", s_cell), Paragraph("64-d", s_cell), Paragraph("47,728", s_cell)],
        [Paragraph("GRU Core", s_cell), Paragraph("concat(128+64+64+64)", s_cell), Paragraph("Single-layer nn.GRU(320, 256)", s_cell), Paragraph("256-d", s_cell), Paragraph("443,904", s_cell)],
        [Paragraph("Policy / Value / Aux", s_cell), Paragraph("GRU hidden h (256-d)", s_cell), Paragraph("2-layer MLPs (12 factored / 1 / 2)", s_cell), Paragraph("12 / 1 / 2", s_cell), Paragraph("84,047", s_cell)],
    ]
    t_mod = Table(mod_rows, colWidths=[92 * pt, 122 * pt, 185 * pt, 62 * pt, 82 * pt])
    t_mod.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), LIGHT_BG),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t_mod)
    story.append(Spacer(1, 3))

    # 3. Spatial Memory Design
    story.append(Paragraph("3. Spatial Memory Design &amp; Per-Map Reset", s_h1))
    story.append(Paragraph(
        "<b>Egocentric Kinematic Grid (SpatialGridMemory):</b> Maintains a 6&times;32&times;32 grid at 80.0 map units/cell "
        "(2560&times;2560 coverage) across channels [0: free/visited, 1: wall, 2: door, 3: locked_door, 4: item/key, 5: enemy]. "
        "Each 4-tic step warps the prior grid via <font face='Courier'>F.grid_sample</font> using ego-frame velocity "
        "(vitals[14:16]&times;4) and calibrated ViZDoom turn step (14.0625&deg; = 0.2454 rad). Free-space rays carve CH_FREE and clear "
        "CH_DOOR, CH_LOCKED, and CH_ITEM once doors open or items are picked up; hit endpoints and FOV entities splat into their channels "
        "with persistence decays (0.9995 locked doors, 0.999 walls, 0.65 enemies). <i>Note:</i> <font face='Courier'>use_depth=False</font> "
        "(depth CNN omitted to avoid buffer-rendering overhead). <b>Reset:</b> <font face='Courier'>DoomAgent.reset()</font> zeroes the "
        "GRU hidden state, <font face='Courier'>prev_action</font>, and the entire 6&times;32&times;32 grid before every map.",
        s_body,
    ))

    story.append(PageBreak())

    # PAGE 2
    # 4. Training & Exploration Pipeline
    story.append(Paragraph("4. Training, Exploration &amp; Curriculum Pipeline", s_h1))
    story.append(Paragraph(
        "&bull; <b>Custom Recurrent PPO (training/ppo.py):</b> Written from scratch with GAE (&gamma;=0.99, &lambda;=0.95), "
        "clip=0.2, 4 epochs &times; 4 minibatches over 32–64-step sequences carrying stored GRU states and done masks, "
        "grad clip 0.5, aux BCE loss (24-step key/locked-door memory), and AdamW (lr=3e-4 down to 8e-5 in late polish).",
        s_bullet,
    ))
    story.append(Paragraph(
        "&bull; <b>Dual Exploration:</b> Random Network Distillation (RNDModule on 320-d features, Welford normalized) combined with "
        "episodic 64&times;64 unique-cell count bonuses (full bonus up to 50 cells while searching for keys on T3/T4, 0.3&times; past saturation).",
        s_bullet,
    ))
    story.append(Paragraph(
        "&bull; <b>Reward Shaping (training/envs.py):</b> Exit +20.0+5.0&times;rem_frac; keycard +8.0; locked door +6.0; door +1.0; "
        "kill +1.5; death -10.0; damage taken -0.05/hp (-0.08 below 40 HP); medkit heal +0.10..0.25/hp; armor +0.05/pt; "
        "training-only BFS subgoal shaping (compute_subgoal_bfs, 0.40&rarr;0.65 weight, 2.5&times; within 3 cells) guiding unkeyed "
        "agents to keys then locked doors/exit; penalties for USE spam (-0.04/-0.08), blind fire (-0.03), and unkeyed gate push (-0.05), "
        "exempting 180&deg; turn-arounds (&le;14 steps) from the -0.04 idle penalty.",
        s_bullet,
    ))
    story.append(Paragraph(
        "&bull; <b>7-Stage Curriculum &amp; Map Pool (training/curriculum.py, mapgen.py):</b> Progressed across 5,261,312 total env steps "
        "on an Apple M2 (8 cores, 16 GB RAM, CPU-only, 8 workers) from Stage 1 (combat, auto-open doors) &rarr; Stage 2 (multi-room) "
        "&rarr; Stage 3 (keycards) &rarr; Stage 4 (gauntlet + Freedoom2 MAP01–03) &rarr; Stage 5 (keycard gauntlet) &rarr; Stage 6 (55% T4, seq=64) "
        "&rarr; Stage 7 (70% T4, seq=64). Trained on 16 procedural UDMF maps/tier with per-tier tick caps matching eval (1400/2100/2800/3500); "
        "16 held-out maps (seed_offset=90000) were never trained on.",
        s_bullet,
    ))

    # 5. Implementation Notes
    story.append(Paragraph("5. Implementation &amp; Submission Notes", s_h1))
    story.append(Paragraph(
        "&bull; <b>Self-Contained Inference (submission/agent.py):</b> <font face='Courier'>DoomAgent</font> loads "
        "<font face='Courier'>submission/weights/raymem.pt</font> (Phase 21 <font face='Courier'>best.pt</font>, step 120,832, Git LFS "
        "<font face='Courier'>e6d0fc1d02</font>), pins <font face='Courier'>torch.set_num_threads(1)</font>, imports only "
        "<font face='Courier'>models.raymem</font> (zero <font face='Courier'>training/</font> imports), and samples with "
        "<font face='Courier'>temperature=0.25</font>. Pure neural decisions only; no rule trees, A*, or atan2 aimbots.",
        s_bullet,
    ))
    story.append(Paragraph(
        "&bull; <b>Validation &amp; Tests:</b> <font face='Courier'>validate.py</font> <b>PASSED</b> (3.0 MB repo, no extra packages in "
        "<font face='Courier'>submission/requirements.txt</font>, 0.6s init, 44 steps exit on <font face='Courier'>two_rooms.wad:MAP01</font>, "
        "p50 1.1 ms, p99 2.6 ms); <font face='Courier'>pytest tests/test_env.py tests/test_raymem.py</font> <b>22 passed</b>.",
        s_bullet,
    ))

    # 6. Key Outcomes
    story.append(Paragraph("6. Key Outcomes, Latency &amp; Ablations", s_h1))
    res_rows = [
        [Paragraph("<b>Benchmark / Check</b>", s_cell_b), Paragraph("<b>Scope / Config</b>", s_cell_b), Paragraph("<b>Key Verified Metrics</b>", s_cell_b)],
        [Paragraph("validate.py", s_cell), Paragraph("two_rooms.wad:MAP01", s_cell), Paragraph("PASSED | 44 steps exit | 0.6s init | p50 1.1 ms | p99 2.6 ms | 3.0 MB", s_cell)],
        [Paragraph("1-CPU Latency", s_cell), Paragraph("500 steps, 1 thread", s_cell), Paragraph("0.69 ms mean | 0.68 ms p50 | 0.79 ms p95 | 0.94 ms p99 | 692,689 params", s_cell)],
        [Paragraph("training.eval (t=0.85)", s_cell), Paragraph("16 held-out maps (T1–T4)", s_cell), Paragraph("T1 75% | T2 75% | T3 50% (0.75 keys, 0.50 ldoors) | T4 0% (0.75 keys, 7.25 kills)", s_cell)],
        [Paragraph("75-Map Unseen (t=0.25)", s_cell), Paragraph("5 seeds &times; 15 maps (P21)", s_cell), Paragraph("70.7% overall (53/75) | T1 85% | T2 85% | T3 85% | T4 13.3% | 10 dead / 12 to", s_cell)],
        [Paragraph("Phase 2 Ablation (80k)", s_cell), Paragraph("No-Grid vs Grid+RND", s_cell), Paragraph("Composite 11.94 &rarr; 18.13 (+51.8%) | T2 cells 15.8&rarr;20.0 | T2 dmg 79.8&rarr;51.5", s_cell)],
    ]
    t_res = Table(res_rows, colWidths=[110 * pt, 115 * pt, 318 * pt])
    t_res.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), LIGHT_BG),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t_res)
    story.append(Spacer(1, 5))

    # Two charts side-by-side
    img1 = Image(str(c1), width=265 * pt, height=106 * pt)
    img2 = Image(str(c2), width=270 * pt, height=106 * pt)
    t_charts = Table([[img1, img2]], colWidths=[269 * pt, 274 * pt])
    t_charts.setStyle(TableStyle([
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(t_charts)
    story.append(Spacer(1, 4))

    # 7. Limitations & Future Work
    story.append(Paragraph("7. Honest Limitations &amp; Future Work", s_h1))
    story.append(Paragraph(
        "&bull; <b>Tier 4 Multi-Lock Gauntlets:</b> Unseen T4 exit rate is 13.3% (P21, 75-map) to 20.0% (P16/P19); sustained 100+ damage "
        "from ChaingunGuys/Demons and 2-key backtracking remain the primary failure mode. Also, <font face='Courier'>RAY_LOCKED=3</font> "
        "does not expose door color (red/blue/yellow), requiring trial-and-error if multiple locked doors exist.",
        s_bullet,
    ))
    story.append(Paragraph(
        "&bull; <b>Exit Visibility &amp; Classic Maps:</b> Exits (<font face='Courier'>GATE3</font>) are floor sectors invisible to rays/entities, "
        "causing occasional timeouts even after clearing rooms; on unseen classic Freedoom2 MAP01–03, the agent explores 31–108 cells "
        "without finishing within 3,500 ticks. Future work: lightweight depth-buffer exit/ledge cueing and longer-horizon hierarchical subgoal memory.",
        s_bullet,
    ))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "<b>Data sources:</b> models/raymem.py, submission/agent.py, training/envs.py, training/curriculum.py, training/ppo.py, "
        "training/mapgen.py, training/checkpoints/*/summary.json, NOTES.md, validate.py, and training.eval outputs (2026-11-27).",
        s_foot,
    ))

    doc.build(story)
    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    build_pdf()
