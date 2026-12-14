"""Build dark-theme 16:9 PowerPoint reference slides matching the project presentation palette."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Tuple

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

import _paths  # noqa: F401
from _paths import PROJECT_ROOT

# Palette matched to paper/figures/generate_slide_figures.py swoosh theme
BG = RGBColor(0x00, 0x00, 0x00)
CARD_BG = RGBColor(0x14, 0x14, 0x14)
BORDER_MUTED = RGBColor(0x33, 0x33, 0x33)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
MUTED = RGBColor(0xC2, 0xC2, 0xC2)
RED = RGBColor(0xFF, 0x5A, 0x5A)
ORANGE = RGBColor(0xFF, 0x98, 0x00)
YELLOW = RGBColor(0xFF, 0xC1, 0x07)
GREEN = RGBColor(0x4C, 0xAF, 0x50)
CYAN = RGBColor(0x00, 0xBC, 0xD4)

FONT_FAMILY = "Arial"


def _set_dark_bg(slide) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = BG


def _add_header(slide, title: str, subtitle: str, accent: RGBColor = CYAN) -> None:
    tb = slide.shapes.add_textbox(Inches(0.50), Inches(0.22), Inches(12.33), Inches(0.75))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.name = FONT_FAMILY
    r.font.size = Pt(24)
    r.font.bold = True
    r.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.space_before = Pt(2)
    r2 = p2.add_run()
    r2.text = subtitle
    r2.font.name = FONT_FAMILY
    r2.font.size = Pt(12)
    r2.font.color.rgb = MUTED

    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.50), Inches(0.96), Inches(12.33), Inches(0.025))
    line.fill.solid()
    line.fill.fore_color.rgb = accent
    line.line.fill.background()


def _add_card(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    accent: RGBColor,
    bullets: Iterable[Tuple[str, str]],
    body_pt: float = 11.0,
    space_after_pt: float = 6.0,
) -> None:
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    card.adjustments[0] = 0.03
    card.fill.solid()
    card.fill.fore_color.rgb = CARD_BG
    card.line.color.rgb = accent
    card.line.width = Pt(1.5)

    tf = card.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = Inches(0.16)
    tf.margin_right = Inches(0.14)
    tf.margin_top = Inches(0.12)
    tf.margin_bottom = Inches(0.10)

    p_hdr = tf.paragraphs[0]
    p_hdr.alignment = PP_ALIGN.LEFT
    p_hdr.space_after = Pt(7)
    r_hdr = p_hdr.add_run()
    r_hdr.text = title
    r_hdr.font.name = FONT_FAMILY
    r_hdr.font.size = Pt(14)
    r_hdr.font.bold = True
    r_hdr.font.color.rgb = accent

    for lead, rest in bullets:
        p = tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(space_after_pt)
        if lead:
            r_lead = p.add_run()
            r_lead.text = f"• {lead}: "
            r_lead.font.name = FONT_FAMILY
            r_lead.font.size = Pt(body_pt)
            r_lead.font.bold = True
            r_lead.font.color.rgb = WHITE

            r_body = p.add_run()
            r_body.text = rest
            r_body.font.name = FONT_FAMILY
            r_body.font.size = Pt(body_pt)
            r_body.font.color.rgb = MUTED
        else:
            r_body = p.add_run()
            r_body.text = f"• {rest}"
            r_body.font.name = FONT_FAMILY
            r_body.font.size = Pt(body_pt)
            r_body.font.color.rgb = MUTED


def _add_image_fit(slide, img_path: Path, x: float, y: float, max_w: float, max_h: float) -> Tuple[float, float]:
    with Image.open(img_path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    w = iw * scale
    h = ih * scale
    px = x + (max_w - w) / 2.0
    py = y + (max_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(px), Inches(py), width=Inches(w), height=Inches(h))
    return w, h


def build_slide_1_motivation(prs: Presentation, results_dir: Path) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_dark_bg(slide)
    _add_header(
        slide,
        "1. Motivation: Interpretable RL for Low-Dose CT Denoising",
        "Balancing patient radiation safety with diagnostic fidelity and step-by-step transparency",
        accent=YELLOW,
    )

    _add_card(
        slide,
        x=0.50,
        y=1.14,
        w=5.55,
        h=2.82,
        title="Clinical Perspective — Dose vs. Noise",
        accent=RED,
        bullets=[
            ("Radiation Reduction", "Standard LDCT cuts dose to ~1/5–1/7; this benchmark tests 1/10 (Chest) and 1/4 (Liver) doses."),
            ("Quantum Noise Tradeoff", "Heavy speckle at 1/10 dose obscures soft tissue vs. Full-Dose NDCT (28.08 dB avg input PSNR, 135.69 HU RMSE)."),
            ("Heterogeneous Scans", "One fixed filter either blurs crisp ribs/vessels or leaves soft tissue grainy."),
        ],
        body_pt=12.2,
        space_after_pt=8.0,
    )

    _add_card(
        slide,
        x=0.50,
        y=4.14,
        w=5.55,
        h=2.92,
        title="AI Perspective — Outcome + Explainability",
        accent=CYAN,
        bullets=[
            ("Beyond Black-Box DL", "U-Net & CoreDiff map pixels in opaque passes with fixed compute and no decision trace."),
            ("Auditable Actions", "Choosing classical filters lets clinicians inspect which filter ran, where, and why."),
            ("Learned Stopping (STOP)", "Agent decides when image quality is good enough to stop instead of forcing a fixed cap."),
        ],
        body_pt=12.2,
        space_after_pt=8.0,
    )

    # Visual box on the right
    img_card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.22), Inches(1.14), Inches(6.61), Inches(5.92))
    img_card.adjustments[0] = 0.02
    img_card.fill.solid()
    img_card.fill.fore_color.rgb = BG
    img_card.line.color.rgb = BORDER_MUTED
    img_card.line.width = Pt(1.0)

    fig0 = results_dir / "fig0_motivation_ldct_ndct_2x2.png"
    _add_image_fit(slide, fig0, x=6.30, y=1.22, max_w=6.45, max_h=5.32)

    cap = slide.shapes.add_textbox(Inches(6.30), Inches(6.58), Inches(6.45), Inches(0.40))
    ctf = cap.text_frame
    ctf.word_wrap = True
    cp = ctf.paragraphs[0]
    cp.alignment = PP_ALIGN.CENTER
    cr = cp.add_run()
    cr.text = "Held-out test_35 slices shown on shared [-160, 240] HU soft-tissue window."
    cr.font.name = FONT_FAMILY
    cr.font.size = Pt(10.5)
    cr.font.color.rgb = MUTED


def build_slide_2_environment(prs: Presentation, results_dir: Path) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_dark_bg(slide)
    _add_header(
        slide,
        "2. Environment: Raw MDP, Evolution & State/Action Engineering",
        "Progression from raw scanner pixels to engineered diagnostics and spatial 2.5D policy heads (what enters Q(s,a) and pi(s))",
        accent=CYAN,
    )

    _add_card(
        slide,
        x=0.50,
        y=1.12,
        w=3.95,
        h=3.45,
        title="Raw MDP & Evolution (env.py)",
        accent=RED,
        bullets=[
            ("Raw State", "512×512 float32 CT slice I(t) over [-1024, 3072] HU → [0, 1], plus step t."),
            ("Raw Actions (11)", "STOP (0), Gauss (3×3, 5×5), Median (3×3, 5×5), Bilateral (Mild/Med/Strong), NLM (Light/Med), Unsharp_Mild."),
            ("Transitions", "Filter updates slice sequentially: I(t+1) = F_a(I(t)), t += 1. STOP ends episode (max_steps = 20)."),
            ("Raw Q(s,a) Input", "1×128×128 downsampled I(t) (4-layer CNN) + [t/20] (MLP) → 11 Q-values."),
        ],
        body_pt=11.0,
        space_after_pt=5.5,
    )

    _add_card(
        slide,
        x=4.69,
        y=1.12,
        w=3.95,
        h=3.45,
        title="Engineered State (Q & pi)",
        accent=YELLOW,
        bullets=[
            ("Why Raw Fails", "Soft tissue sits in [-160, 240] HU (~10% of 4096 range) with zero filter history."),
            ("4×128×128 Channels", "[soft_win, metric_win [-1000,1000], residual 0.5+(I(t)-I(0))/0.15, Sobel_grad]."),
            ("10-Dim Stats Vector", "step, is_step0, MAD noise, noise ratio vs. input, soft std, mean/p90 grad, lung/soft fracs, RMSE_in."),
            ("Action Alignment", "I(t) - I(0) and noise ratio tell Q/pi how much filtering ran so 1/4 liver stops in 1 step."),
        ],
        body_pt=11.0,
        space_after_pt=5.5,
    )

    _add_card(
        slide,
        x=8.88,
        y=1.12,
        w=3.95,
        h=3.45,
        title="Spatial G×G + 2.5D (v1 / v2)",
        accent=CYAN,
        bullets=[
            ("7×128×128 + Stats", "Adds [z-1, z+1] neighbor slices & active_mask + (10, G, G) local patch stats."),
            ("Spatial pi(a | s)", "SpatialActorCriticNetwork mixes CNN + stats via 3×3 conv → G² heads & (G,G) values."),
            ("Aligned 2.5D Actions", "13 (v1) or 14 (v2) actions: Unsharp_Gentle, Bilateral_2p5D, NLM_2p5D, NLM_2p5D_Strong."),
            ("Masking & Blending", "Stopped cells masked to STOP; 16 px cosine feathering blends 512×512 cleanly (max 12 steps)."),
        ],
        body_pt=11.0,
        space_after_pt=5.5,
    )

    # Bottom visual strip showing actual engineered channels + spatial map
    strip = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.50), Inches(4.72), Inches(12.33), Inches(2.48))
    strip.adjustments[0] = 0.02
    strip.fill.solid()
    strip.fill.fore_color.rgb = BG
    strip.line.color.rgb = BORDER_MUTED
    strip.line.width = Pt(1.0)

    fig0b = results_dir / "fig0b_env_channels_C218_slice_0066.png"
    _add_image_fit(slide, fig0b, x=0.58, y=4.76, max_w=12.17, max_h=2.16)

    cap = slide.shapes.add_textbox(Inches(0.58), Inches(6.92), Inches(12.17), Inches(0.26))
    ctf = cap.text_frame
    cp = ctf.paragraphs[0]
    cp.alignment = PP_ALIGN.CENTER
    cr = cp.add_run()
    cr.text = "Visualizing Q(s,a) / pi(s) inputs on C218 slice_0066 (1/10 Chest): Raw [-1024, 3072] HU vs. engineered channels after 1 step and 16×16 spatial stopping map."
    cr.font.name = FONT_FAMILY
    cr.font.size = Pt(9.8)
    cr.font.color.rgb = MUTED


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate reference PowerPoint slides")
    p.add_argument("--results_dir", type=str, default=str(PROJECT_ROOT / "results"))
    p.add_argument("--out", type=str, default=str(PROJECT_ROOT / "presentation" / "RL_Final_Project_Slides.pptx"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    build_slide_1_motivation(prs, results_dir)
    build_slide_2_environment(prs, results_dir)
    build_slide_approaches_table(prs, light_theme=False)

    prs.save(str(out_path))
    print(f"Saved presentation ({len(prs.slides)} slides) to {out_path}")

    light_prs = Presentation()
    light_prs.slide_width = Inches(13.333)
    light_prs.slide_height = Inches(7.5)
    build_slide_approaches_table(light_prs, light_theme=True)
    light_path = out_path.parent / "RL_Approaches_Table_Light.pptx"
    light_prs.save(str(light_path))
    print(f"Saved cream-matched editable table slide to {light_path}")


def build_slide_approaches_table(prs: Presentation, light_theme: bool = False) -> None:
    """Create a slide with a native editable table summarizing all additional RL approaches."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    if light_theme:
        bg_rgb = RGBColor(0xEE, 0xEC, 0xE6)
        hdr_bg = RGBColor(0x2B, 0x34, 0x40)
        row_even = RGBColor(0xFF, 0xFF, 0xFF)
        row_odd = RGBColor(0xF6, 0xF4, 0xEF)
        row_hi = RGBColor(0xE3, 0xF2, 0xFD)
        txt_main = RGBColor(0x1E, 0x1E, 0x1E)
        txt_sub = RGBColor(0x45, 0x45, 0x45)
        txt_hdr = RGBColor(0xFF, 0xFF, 0xFF)
        accent_left = RGBColor(0x1E, 0x60, 0x91)
        accent_right = RGBColor(0x2A, 0x7B, 0x4C)
        card_fill = RGBColor(0xFA, 0xF8, 0xF4)
        card_border = RGBColor(0xC8, 0xC4, 0xBC)
        line_accent = RGBColor(0x2B, 0x34, 0x40)
    else:
        bg_rgb = BG
        hdr_bg = RGBColor(0x1F, 0x2A, 0x36)
        row_even = RGBColor(0x12, 0x12, 0x12)
        row_odd = RGBColor(0x19, 0x19, 0x19)
        row_hi = RGBColor(0x0D, 0x26, 0x2C)
        txt_main = WHITE
        txt_sub = MUTED
        txt_hdr = YELLOW
        accent_left = ORANGE
        accent_right = CYAN
        card_fill = CARD_BG
        card_border = BORDER_MUTED
        line_accent = CYAN

    slide_fill = slide.background.fill
    slide_fill.solid()
    slide_fill.fore_color.rgb = bg_rgb

    tb = slide.shapes.add_textbox(Inches(0.50), Inches(0.24), Inches(12.33), Inches(0.72))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "ADDITIONAL APPROACHES — SETUP, REWARDS & EPISODES" if light_theme else "Additional Approaches: State, Reward, Hyperparameters & Episodes"
    r.font.name = "Georgia" if light_theme else FONT_FAMILY
    r.font.size = Pt(24)
    r.font.bold = not light_theme
    r.font.color.rgb = txt_main

    p2 = tf.add_paragraph()
    p2.space_before = Pt(2)
    r2 = p2.add_run()
    r2.text = "Iterative improvements from Baseline Raw DQN → Engineered DDQN → Global PPO → Spatial 2.5D PPO (v1 & v2)"
    r2.font.name = FONT_FAMILY
    r2.font.size = Pt(11.5)
    r2.font.color.rgb = txt_sub

    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.50), Inches(0.98), Inches(12.33), Inches(0.025))
    rule.fill.solid()
    rule.fill.fore_color.rgb = line_accent
    rule.line.fill.background()

    rows_data = [
        ["Stage / Approach", "State & Network", "Reward (w_edge)", "Key Hyperparameters", "Steps / Episodes"],
        [
            "1. Engineered DDQN",
            "4×128×128 + 10-d\nDouble + Dueling DQN",
            "edge_aware (w_edge=250)\n0.25·ΔPSNR + 10·ΔSSIM - 250·Δedge",
            "lr=1e-4, bs=64, buf=40k,\ngamma=0.99, eps: 1.0→0.05",
            "80,000 steps\n8,429 eps",
        ],
        [
            "2a. Global PPO Ablations\n(w=250, w=0, Cap=4)",
            "4×128×128 + 10-d\nCTPolicyBackbone Actor-Critic",
            "w_edge ∈ {0, 250};\nCap=4 truncates at 4 steps",
            "lr=2.5e-4 (anneal), roll=1024,\nbs=128, epochs=4, clip=0.2, ent=0.015",
            "81,920 steps\n25,963–30,965 eps",
        ],
        [
            "2b. Global PPO Balanced\n(Best Global RL)",
            "4×128×128 + 10-d\nCTPolicyBackbone Actor-Critic",
            "edge_aware (w_edge=75)\n+ voluntary STOP bonuses",
            "lr=2.5e-4, roll=1024, bs=128,\nent=0.025, gae=0.95, max=20",
            "81,920 steps\n26,856 eps",
        ],
        [
            "3a. Spatial 4×4, 8×8, 16×16\n(2.5D PPO v1)",
            "7×128×128 (adds z±1, mask)\n+ (10, G, G) SpatialAC",
            "per-patch edge_aware (w_edge=75)\n+ 13 aligned 2.5D actions",
            "lr=2.5e-4, roll=1024, ent: 0.025→0.008,\n16 px cosine blend, max=12",
            "102,400 steps\n15,939–19,240 eps",
        ],
        [
            "3b. Spatial 4×4, 8×8, 16×16\n(2.5D PPO v2 — Best RL)",
            "7×128×128 + clean z±1 pass\n+ (10, G, G) SpatialAC",
            "masked edge_loss (grad >= 0.045)\n+ NLM_2p5D_Strong (14 actions)",
            "Same PPO schedule + 16 px blend;\n16×16 uses 32×32 px cells",
            "102,400 steps\n18,437–21,774 eps",
        ],
    ]

    tbl_shape = slide.shapes.add_table(len(rows_data), 5, Inches(0.50), Inches(1.12), Inches(12.33), Inches(4.05))
    tbl = tbl_shape.table
    col_widths = [2.35, 2.50, 2.75, 2.98, 1.75]
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)

    for ri, row in enumerate(rows_data):
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.05)
            cell.margin_bottom = Inches(0.05)
            cell.fill.solid()
            if ri == 0:
                cell.fill.fore_color.rgb = hdr_bg
            elif ri == len(rows_data) - 1:
                cell.fill.fore_color.rgb = row_hi
            else:
                cell.fill.fore_color.rgb = row_odd if ri % 2 == 1 else row_even

            ctf = cell.text_frame
            ctf.word_wrap = True
            for li, line_val in enumerate(val.split("\n")):
                p_cell = ctf.paragraphs[0] if li == 0 else ctf.add_paragraph()
                p_cell.alignment = PP_ALIGN.CENTER if (ri == 0 and ci == 4) or ci == 4 else PP_ALIGN.LEFT
                if li > 0:
                    p_cell.space_before = Pt(2)
                run = p_cell.add_run()
                run.text = line_val
                run.font.name = FONT_FAMILY
                run.font.size = Pt(11.0 if ri == 0 else 10.2)
                run.font.bold = (ri == 0 or ci == 0 or ri == len(rows_data) - 1)
                run.font.color.rgb = txt_hdr if ri == 0 else txt_main

    # Bottom 2-bar takeaway row
    bars = [
        (
            0.50,
            "Why Switch From DQN → Global PPO?",
            accent_left,
            "• DDQN stabilized liver (-6.25 -> +1.48 dB), but off-policy Q-values drifted late (85.97 HU RMSE).\n"
            "• On-policy clipped PPO (w_edge=75) eliminated drift, hit 100% STOP, and learned 1 step liver vs. 2.6 chest.",
        ),
        (
            6.78,
            "Why Scale Spatial 2.5D From v1 → v2 (16×16)?",
            accent_right,
            "• Global filters compromised across ribs & parenchyma; Spatial G×G assigns per-cell filters + 16 px blending.\n"
            "• v2 masked flat NDCT speckle in edge_loss (>=0.045), pre-smoothed z±1, and added NLM_2p5D_Strong (34.68 dB).",
        ),
    ]
    for bx, btitle, baccent, btext in bars:
        box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(bx), Inches(5.36), Inches(6.05), Inches(1.78))
        box.adjustments[0] = 0.03
        box.fill.solid()
        box.fill.fore_color.rgb = card_fill
        box.line.color.rgb = baccent if not light_theme else card_border
        box.line.width = Pt(1.5)
        btf = box.text_frame
        btf.word_wrap = True
        btf.margin_left = Inches(0.14)
        btf.margin_right = Inches(0.12)
        btf.margin_top = Inches(0.10)
        bp0 = btf.paragraphs[0]
        bp0.space_after = Pt(4)
        br0 = bp0.add_run()
        br0.text = btitle
        br0.font.name = FONT_FAMILY
        br0.font.size = Pt(12.5)
        br0.font.bold = True
        br0.font.color.rgb = baccent
        for line_txt in btext.split("\n"):
            bp = btf.add_paragraph()
            bp.space_after = Pt(3)
            br = bp.add_run()
            br.text = line_txt
            br.font.name = FONT_FAMILY
            br.font.size = Pt(10.2)
            br.font.color.rgb = txt_main if light_theme else MUTED


if __name__ == "__main__":
    main()
