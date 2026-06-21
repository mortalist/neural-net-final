"""Generate Final_Slides.pptx — 4 slides, 16:9."""
import json
import sys
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import config as C  # noqa: E402

OUT = ROOT / "slides" / "Final_Slides.pptx"

NAVY = RGBColor(0x1A, 0x36, 0x5D)
ORANGE = RGBColor(0xC0, 0x56, 0x21)
GRAY = RGBColor(0x55, 0x55, 0x55)


def add_text(slide, x, y, w, h, lines, size=14, bold=False, color=GRAY,
             bullet=False):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines if isinstance(lines, list) else [lines]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = ("• " + line) if bullet else line
        for run in p.runs:
            run.font.size = Pt(size)
            run.font.bold = bold
            run.font.color.rgb = color
        p.space_after = Pt(6)
    return tb


def add_title(slide, text, sub=None):
    add_text(slide, 0.5, 0.25, 12.3, 0.9, text, size=28, bold=True, color=NAVY)
    if sub:
        add_text(slide, 0.5, 1.0, 12.3, 0.5, sub, size=14, color=ORANGE)


def add_pic(slide, name, x, y, w):
    f = C.FIG_DIR / name
    if f.exists():
        slide.shapes.add_picture(str(f), Inches(x), Inches(y), width=Inches(w))


def build():
    n = json.loads(C.RESULTS_JSON.read_text())
    rt = pd.read_csv(C.REACTION_CSV)
    med_s = rt[rt.scheduled == 1].lag_min.median()
    med_u = rt[rt.scheduled == 0].lag_min.median()

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ---- slide 1: motivation / problem ------------------------------------
    s = prs.slides.add_slide(blank)
    add_title(s, "Event Fingerprinting in Financial Markets",
              "Real-time event detection & typing from price movement signatures — "
              "Jung Seunghyun · Intro to Neural Networks · UIC Yonsei")
    add_text(s, 0.6, 1.7, 6.6, 4.6, [
        "EMH: 1-min returns ≈ random walk … except when an event hits",
        "FOMC, CPI, geopolitical shocks, earnings leave non-random "
        "signatures: impulse + volatility burst + volume surge",
        "Classical event studies: event known → measure reaction",
        "This project inverts it: price path alone → P(event now) "
        "+ event type, in real time",
        "Pipeline: TDNN delay-line encoder → MLP detector → LVQ typer",
        "100% classical NNs (Hagan), implemented from scratch in NumPy",
    ], size=16, bullet=True)
    add_pic(s, "fingerprints.png", 7.4, 2.0, 5.5)
    add_text(s, 7.4, 6.5, 5.5, 0.5,
             "Average |return|/σ fingerprints per event category", size=11)

    # ---- slide 2: event DB & reaction times --------------------------------
    s = prs.slides.add_slide(blank)
    add_title(s, "45 curated events · How fast does the market react?")
    add_text(s, 0.6, 1.5, 6.4, 4.8, [
        "100 events (2011–2025), minute-verified timestamps, 4 categories: "
        "monetary / macro / geopolitical / earnings",
        "Brexit 2016, SVB collapse, yen-carry 2024, tariff-pause tweet "
        "(+9.5% in minutes), Trump shot, DeepSeek, COVID breakers …",
        "Earnings: AAPL, MSFT, GOOGL, META, AMZN, TSLA, NVDA, AMD — "
        "both the 2022 miss cycle and 2023-24 AI beat cycle",
        "24h ES/NQ futures (Databento 1-min) capture weekend & overnight "
        "shocks; 9 equity symbols for single-name events",
        f"Reaction = first |return| > 3σ of prior 30 min → median lag "
        f"{med_s:.0f} min (scheduled) vs {med_u:.0f} min (unscheduled)",
        "Window: −10…+5 min × 3 features (norm. return, volume z, range z)",
    ], size=14, bullet=True)
    add_pic(s, "reaction_lag_hist.png", 7.2, 1.8, 5.6)

    # ---- slide 3: architecture & results -----------------------------------
    s = prs.slides.add_slide(blank)
    add_title(s, "Architecture & Results",
              f"test AUC {n['test_auc']:.3f} · LVQ 4-way accuracy "
              f"{n['lvq_test_accuracy']:.2f} (chance 0.25)")
    add_text(s, 0.6, 1.6, 5.6, 4.6, [
        "TDNN: tapped delay line 45 → 24 tansig → 12 tansig",
        "MLP head → logsig = P(event-driven) — backprop + momentum "
        "(lr 0.01, mom 0.9), early stop on val AUC",
        f"Backprop verified vs numerical gradients "
        f"(max rel. err {n['gradient_check_max_rel_err']:.0e})",
        "LVQ1 + LVQ2.1, 6 prototypes × 4 classes on the delay-line window",
        f"Ablation: LVQ on binary fingerprint only "
        f"{n['lvq_encoded_ablation_accuracy']:.2f} → representations are "
        "task-specific",
        "Split by event 70/15/15 — test events never seen in training",
    ], size=15, bullet=True)
    add_pic(s, "learning_curve.png", 6.4, 1.6, 3.6)
    add_pic(s, "roc_test.png", 10.1, 1.6, 2.9)
    add_pic(s, "lvq_confusion.png", 6.4, 4.3, 3.4)
    add_pic(s, "replay_example.png", 9.9, 4.3, 3.2)

    # ---- slide 4: live demo & applications ---------------------------------
    s = prs.slides.add_slide(blank)
    add_title(s, "Live Monitor & Applications")
    add_text(s, 0.6, 1.5, 6.2, 4.8, [
        "Streamlit app: live yfinance 1-min feed → price + external-pressure "
        "gauge + event-type badge",
        "Replay mode: any cached event day re-played causally — alarm fires "
        "minutes after reaction onset on unseen events",
        "Algorithmic trading: regime filter / event confirmation",
        "Risk management: automatic hedge trigger before humans read the news",
        "Surveillance: event fingerprint before any announcement ⇒ possible "
        "information leakage",
        "Limits: few events per class, blurred category borders, 5-min "
        "decision delay by design",
    ], size=15, bullet=True)
    add_pic(s, "replay_example.png", 7.1, 1.7, 5.7)
    add_text(s, 7.1, 6.4, 5.7, 0.5,
             "Held-out event replay: probability spikes within minutes of onset",
             size=11)

    prs.save(OUT)
    print(f"saved {OUT} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build()
