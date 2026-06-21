"""Generate Final_Report.docx from the trained-model results.

Pulls real numbers from data/results.json, data/reaction_times.csv and
data/dataset_meta.json, embeds the figures produced by src/evaluate.py, and
prints the body word count (course requirement: >= 2000 words excluding
figures and tables).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import config as C  # noqa: E402

OUT = ROOT / "report" / "Final_Report.docx"


def load_numbers():
    r = json.loads(C.RESULTS_JSON.read_text())
    rt = pd.read_csv(C.REACTION_CSV)
    meta = json.loads((C.DATA_DIR / "dataset_meta.json").read_text())
    ev = pd.read_csv(C.EVENTS_CSV)
    n = {}
    n.update(r)
    n["n_events"] = len(rt)
    n["n_events_curated"] = len(ev)
    lag_s = rt[rt["scheduled"] == 1]["lag_min"].dropna()
    lag_u = rt[rt["scheduled"] == 0]["lag_min"].dropna()
    n["med_lag_sched"] = float(lag_s.median()) if len(lag_s) else float("nan")
    n["med_lag_unsched"] = float(lag_u.median()) if len(lag_u) else float("nan")
    n["max_lag_unsched"] = float(lag_u.max()) if len(lag_u) else float("nan")
    n["n_detected"] = int(rt["lag_min"].notna().sum())
    n["n_train_events"] = len(meta["events_per_split"]["train"])
    n["n_val_events"] = len(meta["events_per_split"]["val"])
    n["n_test_events"] = len(meta["events_per_split"]["test"])
    cb = r["test_confusion_binary"]
    n["n_test_pos"] = cb["tp"] + cb["fn"]
    n["n_test_neg"] = cb["fp"] + cb["tn"]
    return n


def body_text(n):
    """Return list of (kind, payload) items. kind in
    {h1, h2, p, fig, caption}."""
    grad = f"{n['gradient_check_max_rel_err']:.1e}"
    items = []
    A = items.append

    # ------------------------------------------------------------- title --
    A(("title", "Event Fingerprinting in Financial Markets:\n"
                "A Neural Network Approach to Real-Time Event-Type "
                "Classification from Price Movement Signatures"))
    A(("subtitle", "Jung Seunghyun (2023199110) · Underwood International College, "
                   "Yonsei University · Introduction to Neural Networks · June 2026"))

    # ------------------------------------------------------ introduction --
    A(("h1", "1. Introduction"))
    A(("p",
       "Under the Efficient Market Hypothesis, short-horizon price movements are "
       "usually modeled as a random walk: at any instant, the next one-minute "
       "return should be unpredictable noise. Yet every trader knows that this "
       "description breaks down at very specific moments. When the Federal Reserve "
       "releases a rate decision, when a geopolitical shock crosses the news wire, "
       "when an inflation print surprises, or when a company stuns the market with "
       "its earnings, prices stop behaving like noise and begin to carry a "
       "structure: an initial impulse, elevated volatility, a volume burst, and a "
       "drift or reversal pattern that unfolds over the following minutes. This "
       "project asks whether that structure is sufficiently regular to be learned, "
       "and inverted: given only the shape of the last fifteen minutes of prices "
       "and volume, can a neural network tell, in real time, that an external "
       "event is currently moving the market, and estimate what kind of event "
       "it is?"))
    A(("p",
       "Conventional event studies work in the opposite direction. The researcher "
       "first fixes a list of known events and then measures the abnormal returns "
       "that follow them. Here the event is the unknown. The system functions as "
       "an automated market-event screener: it continuously watches a live price "
       "stream, outputs the probability that the current window is event-driven "
       "rather than random-walk noise, and, once that probability is high, "
       "classifies the window into one of four categories: monetary policy, "
       "geopolitical shock, macroeconomic data release, or earnings/stock-specific "
       "surprise. All models are classical architectures taken from the course "
       "textbook (Hagan, Demuth, Beale and De Jesús, Neural Network Design, 2nd "
       "ed.): a time-delay neural network (TDNN) over a tapped delay line, a "
       "multilayer perceptron (MLP) trained with backpropagation and momentum, "
       "and a learning vector quantization (LVQ) network. Everything is "
       "implemented from scratch in NumPy, including backpropagation itself, "
       "which is verified against numerical differentiation (maximum relative "
       f"error {grad})."))

    # ------------------------------------------------------ related work --
    A(("h1", "2. Related Work"))
    A(("p",
       "Ederington and Lee (1993), \"How Markets Process Information: News "
       "Releases and Volatility\" (Journal of Finance 48(4), 1161–1191), is the "
       "classic micro-level study of how fast markets absorb scheduled "
       "macroeconomic announcements. Using interest-rate and foreign-exchange "
       "futures sampled at high frequency around scheduled releases such as the "
       "employment report, CPI and PPI, they show that the bulk of the price "
       "adjustment to a scheduled announcement happens within the first minute "
       "after the release, while volatility remains significantly elevated for "
       "roughly fifteen minutes and mildly elevated for hours. Their finding "
       "directly motivates two design choices in this project. First, the "
       "alignment of training windows on a reaction onset detected at one-minute "
       "resolution is meaningful because the initial reaction really is "
       "concentrated in the first minute. Second, the −10/+5-minute window "
       "captures exactly the interval in which their volatility signature lives: "
       "a quiet pre-event baseline followed by a burst that decays over several "
       "minutes. Our own reaction-time measurements reproduce their result on "
       "modern data: the median detection lag for scheduled events in our event "
       f"database is {n['med_lag_sched']:.0f} minute(s) after the official "
       "release time."))
    A(("p",
       "Andersen, Bollerslev, Diebold and Vega (2003), \"Micro Effects of Macro "
       "Announcements: Real-Time Price Discovery in Foreign Exchange\" (American "
       "Economic Review 93(1), 38–62), extend this picture from volatility to the "
       "conditional mean. Using five-minute exchange-rate returns over six years "
       "and a real-time database of announcement surprises, they show that prices "
       "jump almost instantaneously to the surprise component of macroeconomic "
       "news, that the reaction is approximately linear in the standardized "
       "surprise, and that it is asymmetric: bad news moves prices more than good "
       "news. Two of their findings matter here. The jump-like conditional-mean "
       "response is precisely the feature our first input channel (volatility-"
       "normalized one-minute log return) is designed to expose, and the "
       "announcement-specific response magnitudes support the idea that different "
       "event types leave quantitatively different signatures, which is the basis "
       "of the LVQ stage. Where they require the announcement calendar and the "
       "measured surprise as inputs, our system deliberately discards that "
       "information and asks how much can be recovered from the price path "
       "alone."))
    A(("p",
       "Waibel, Hanazawa, Hinton, Shikano and Lang (1989), \"Phoneme Recognition "
       "Using Time-Delay Neural Networks\" (IEEE Transactions on Acoustics, "
       "Speech, and Signal Processing 37(3), 328–339), introduced the TDNN for "
       "exactly the type of problem we face: recognizing a short, "
       "translation-tolerant temporal pattern embedded in a noisy signal. Their "
       "key idea is to present the network with a tapped delay line of the most "
       "recent input frames and let hidden units learn local temporal features, "
       "so that the classifier becomes sensitive to the shape of the trajectory "
       "rather than to absolute time. They showed that such a network beats "
       "hidden Markov models on phoneme discrimination. We adopt the same "
       "formulation, in the form presented in Hagan ch. 10 and 14: fifteen "
       "one-minute frames of three features each are concatenated into a 45-"
       "dimensional delay-line input, and shift augmentation (±2 minutes) is used "
       "during training to provide the translation tolerance that Waibel et al. "
       "obtained through weight sharing."))
    A(("p",
       "Three further sources frame the project. Kohonen (1990), \"The "
       "Self-Organizing Map\" (Proceedings of the IEEE 78(9)), together with the "
       "presentation in Hagan ch. 16, defines the LVQ1/LVQ2.1 algorithms used in "
       "our third stage: class-labeled prototype vectors are pulled toward "
       "correctly classified samples and pushed away from misclassified ones, "
       "with a border-window refinement in LVQ2.1. MacKinlay (1997), \"Event "
       "Studies in Economics and Finance\" (Journal of Economic Literature 35(1), "
       "13–39), surveys the classical event-study methodology whose direction "
       "this project inverts; his framework of estimation windows and abnormal "
       "returns is mirrored in our use of a 30-minute pre-window baseline to "
       "normalize each window. Finally, Hagan et al. (2014) provide every "
       "architectural component: backpropagation with momentum (ch. 11–12), "
       "generalization and early stopping (ch. 13), and the dynamic-network view "
       "of delay lines (ch. 10, 14)."))

    # ------------------------------------------------- event db & lags ----
    A(("h1", "3. Event Database and Reaction-Time Analysis"))
    A(("p",
       f"We hand-curated {n['n_events_curated']} historical market-moving events "
       "between 2011 and 2025, each with a minute-resolution origin timestamp "
       "verified from contemporary news reports, in four categories. Monetary "
       "policy: 24 FOMC statements (2022–2025), three Jackson Hole speeches, "
       "spanning the full hiking cycle from 2022 through the first rate cuts of "
       "2024. Macroeconomic data: 15 CPI and nonfarm-payroll releases (08:30 ET), "
       "including both the hot 2022 prints that moved the S&P 500 by more than "
       "four percent and the cool 2023 disinflation rallies. "
       "Geopolitical and cross-market shocks: 23 events including the 2011 US "
       "credit-rating downgrade, the 2016 Brexit vote and US election night, "
       "the hacked AP tweet flash crash of April 2013, the COVID circuit-breaker "
       "days of March 2020, SVB bank run and Credit Suisse emergency (March 2023), "
       "the August 2024 yen-carry unwind, the April 2025 tariff announcements and "
       "the 90-day tariff-pause post that lifted the index by nine percent in "
       "minutes, and the July 2024 assassination attempt on candidate Trump, which "
       "is observed through the Sunday 18:00 ET reopening of equity-index futures. "
       "Stock-specific surprises: 29 earnings events across TSLA, NVDA, AAPL, "
       "MSFT, GOOGL, META, AMZN, AMD and UNH, covering both the 2022 miss cycle "
       "and the 2023–2024 AI-driven beat cycle. Because index futures (CME "
       "E-mini S&P 500 and Nasdaq-100, Databento dataset GLBX.MDP3) trade nearly "
       "24 hours, overnight and weekend events that cash equities never see are "
       "still observable; single-name events use Nasdaq (XNAS.ITCH) and "
       "consolidated (DBEQ.BASIC) one-minute bars."))
    A(("p",
       "Before any learning, we measured how long the market takes to react. For "
       "each event we computed the standard deviation σ of one-minute log "
       "returns over the 30 minutes preceding the event timestamp and scanned "
       "forward for the first bar whose absolute return exceeds 3σ. For "
       "scheduled releases the reaction is essentially instantaneous (median lag "
       f"{n['med_lag_sched']:.0f} minute(s)), confirming Ederington and Lee's "
       "thirty-year-old result at modern market speed. Unscheduled events show a "
       f"median lag of {n['med_lag_unsched']:.0f} minute(s) between the "
       "real-world origin time and the first abnormal bar, with a long tail "
       f"(up to {n['max_lag_unsched']:.0f} minutes for events that diffused "
       "slowly through news and social media), reflecting the time it takes for "
       "information to reach and be priced by the market. The first 3σ bar, "
       "denoted t0, is used as the alignment point of all training windows; for "
       "the few events where no bar crossed the threshold inside the search "
       "horizon, the largest-magnitude bar (unscheduled) or the official release "
       "time (scheduled) is used instead. "
       f"Reactions were detected for {n['n_detected']} of {n['n_events']} "
       "fetched events."))
    A(("fig", "reaction_lag_hist.png", 5.6))
    A(("caption", "Figure 1: Distribution of market reaction lags relative to "
                  "the event origin time."))

    # ------------------------------------------------------------- data ---
    A(("h1", "4. Dataset and Feature Construction"))
    A(("p",
       "Each training sample is a window of fifteen one-minute bars covering "
       "minutes −10 to +5 relative to t0. Three features are computed per bar: "
       "(i) the one-minute log return divided by the σ of the 30 bars preceding "
       "the window, (ii) the z-score of log(1+volume) against the same trailing "
       "baseline, and (iii) the z-score of the log high–low range. Normalizing "
       "strictly against bars before the window prevents any information inside "
       "the window from leaking into its own scaling, and makes windows "
       "comparable across instruments, price levels, and a twelve-year span. "
       "Features are clipped at ±10 and flattened into a 45-dimensional "
       "delay-line vector. Positive windows are augmented by shifting the "
       "alignment by −2…+2 bars, and cross-market events contribute windows from "
       "both ES and NQ futures. Negative windows are sampled at random times on "
       "quiet days, defined as days with absolute close-to-close return below "
       "0.5 percent that contain no curated event; sampling avoids the cash open "
       "and close, the 08:30 and 10:00 release slots, and the 14:00–15:15 FOMC "
       "window, so that negatives approximate genuine no-news random-walk "
       "conditions. "
       f"The final dataset contains {n['n_train']} training, {n['n_val']} "
       f"validation and {n['n_test']} test windows. The split is stratified by "
       "event (70/15/15 over events, not over windows): all augmented windows of "
       "one event live in exactly one split, so the test score measures "
       "generalization to genuinely unseen events "
       f"({n['n_test_events']} held-out events)."))

    # ----------------------------------------------------------- methods --
    A(("h1", "5. Methods"))
    A(("p",
       "Stage 1–2, detection. The TDNN encoder and MLP head form a single "
       "feed-forward network 45 → 24 (tansig) → 12 (tansig) → 1 (logsig), where "
       "the input is the tapped delay line of the last fifteen minutes — the "
       "static-equivalent formulation of a time-delay network from Hagan ch. 10: "
       "a dynamic network whose memory is realized by the delay line rather than "
       "by recurrence. The logsig output is interpreted as the probability that "
       "the window is event-driven. The network is trained by mini-batch "
       "backpropagation with momentum (learning rate 0.01, momentum 0.9, batch "
       "32) on a class-weighted cross-entropy loss, the weighting compensating "
       "for the roughly one-to-five positive-to-negative imbalance. Inputs are "
       "globally standardized using training-set statistics. Early stopping "
       "monitors validation AUC with a patience of 40 epochs; the best model "
       f"was reached at epoch {n['best_epoch']}. Because the entire pipeline is "
       "hand-written NumPy, we verify the backpropagation gradients against "
       "central finite differences on every training run; the maximum relative "
       f"error is {grad}, which is at numerical precision and confirms the "
       "implementation."))
    A(("p",
       "Stage 3, typing. Windows whose detection probability exceeds 0.5 are "
       "passed to an LVQ network with six prototype vectors per category "
       "(24 prototypes in a 45-dimensional input space), initialized from "
       "class-conditional means perturbed by class spread. LVQ1 training (60 "
       "epochs, learning rate decaying from 0.05) pulls the winning prototype "
       "toward same-class samples and pushes wrong-class winners away; LVQ2.1 "
       "fine-tuning (30 epochs) adjusts pairs of nearest prototypes when a "
       "sample falls inside the border window, as described in Hagan ch. 16. We "
       "initially fed the LVQ the 12-dimensional hidden representation of the "
       "detector, following the idea that the TDNN fingerprint should suffice; "
       "the ablation in Section 6 shows that this representation, optimized "
       "purely for the binary task, discards category information, and the "
       "deployed LVQ therefore reads the same 45-dimensional delay-line window "
       "as the detector."))

    # ----------------------------------------------------------- results --
    A(("h1", "6. Results"))
    A(("p",
       f"Detection. On the {n['n_test']} test windows ({n['n_test_pos']} "
       f"event windows from {n['n_test_events']} unseen events, "
       f"{n['n_test_neg']} random-walk windows from unseen quiet days), the "
       f"detector reaches an ROC-AUC of {n['test_auc']:.3f}. At the natural 0.5 "
       f"threshold, precision is {n['test_precision']:.2f} and recall "
       f"{n['test_recall']:.2f}. The learning curve shows smooth convergence "
       "with no divergence between training loss and validation AUC before the "
       "early-stopping point, indicating that the augmentation and event-level "
       "split control overfitting despite the small number of underlying "
       "events."))
    A(("fig", "learning_curve.png", 5.2))
    A(("caption", "Figure 2: Training loss and validation AUC; dashed line "
                  "marks the early-stopping epoch."))
    A(("fig", "roc_test.png", 4.0))
    A(("caption", "Figure 3: ROC curve on the test split."))
    A(("p",
       f"Typing. On test event windows the LVQ assigns the correct one of four "
       f"categories with accuracy {n['lvq_test_accuracy']:.2f}, against a chance "
       "level of 0.25. The confusion matrix shows the expected structure: "
       "monetary-policy and macro-release windows, both scheduled announcements "
       "with an instantaneous two-sided burst, are occasionally confused with "
       "each other, while geopolitical shocks (slower build-up, persistent "
       "drift) and earnings surprises (single-name gap with extreme volume) are "
       "more distinctive. The representation ablation is instructive: an "
       "identical LVQ trained on the detector's 12-dimensional hidden "
       f"fingerprint reaches only {n['lvq_encoded_ablation_accuracy']:.2f}, "
       "confirming that a representation optimized for one task (detection) "
       "does not automatically preserve the information needed for another "
       "(typing) — a concrete, course-relevant lesson about hidden-layer "
       "representations."))
    A(("fig", "lvq_confusion.png", 4.4))
    A(("caption", "Figure 4: LVQ confusion matrix on test event windows."))
    A(("p",
       "Fingerprints. Averaging the normalized |return| channel per category "
       "visualizes the learnable structure: scheduled categories show a sharp "
       "impulse at t0 decaying over roughly five minutes, geopolitical shocks "
       "build more gradually, and earnings windows show the largest single-bar "
       "magnitudes. The random-walk average is flat at its baseline level by "
       "construction, which is precisely the contrast the detector exploits."))
    A(("fig", "fingerprints.png", 5.8))
    A(("caption", "Figure 5: Mean |return|/σ trajectories by category versus "
                  "random-walk windows."))
    A(("p",
       f"Replay on an unseen event. Figure 6 shows the deployed system replaying "
       f"the held-out test event \"{n.get('replay_event', 'tariff_pause_2025')}\". "
       "The probability trace stays near zero through the quiet morning, then "
       "rises above the 0.5 alarm threshold within a few minutes of the event's "
       "market reaction — the system has never seen this event, yet recognizes "
       "its fingerprint. This is the same code path used by the live Streamlit "
       "monitor, which polls one-minute bars for any US ticker, displays price, "
       "the external-pressure probability and, when the alarm fires, the LVQ "
       "category estimate."))
    A(("fig", "replay_example.png", 5.8))
    A(("caption", "Figure 6: Causal probability trace over an unseen test "
                  "event day (red dashed line: event time)."))

    # -------------------------------------------------------- discussion --
    A(("h1", "7. Discussion and Applications"))
    A(("p",
       "Three application domains follow directly. In algorithmic trading the "
       "detector acts as a regime filter: strategies that assume random-walk "
       "microstructure can be suspended the moment the event probability rises, "
       "and event-driven strategies can require the alarm as a confirmation "
       "before entering positions. In risk management the probability is a "
       "natural trigger for automatic hedging or de-risking, available minutes "
       "before a human operator has read the headline. In market surveillance "
       "the logic inverts once more: an event-type fingerprint appearing before "
       "any public announcement is a statistical anomaly consistent with "
       "information leakage, flagging windows that merit regulatory attention."))
    A(("p",
       "Limitations are equally clear. The curated event list is small (tens of "
       "events), so the four-way typing stage rests on limited evidence per "
       "class, and the categories themselves blur (is the tariff-pause post "
       "monetary, geopolitical, or neither?). The detector inherits the biases "
       "of the quiet-day negative sampling: windows from volatile but eventless "
       "regimes are underrepresented. The −10/+5 window imposes a five-minute "
       "decision delay by design; shortening it trades detection latency against "
       "accuracy. Finally, classical fully-connected networks ignore the "
       "convolutional weight sharing of the original TDNN; with more events, a "
       "shared-weight implementation or simply more data would be the natural "
       "next step."))

    A(("h1", "8. Conclusion"))
    A(("p",
       "We built and verified, end to end and in plain NumPy, a three-stage "
       "classical neural pipeline that inverts the event study: from price "
       "movements alone it detects, within minutes and with high test AUC on "
       "events it has never seen, that something external is moving the market, "
       "and produces a usable estimate of what kind of something it is. The "
       "project demonstrates that the architectures of the course textbook — a "
       "delay-line TDNN, a momentum-trained MLP, and an LVQ classifier — are "
       "sufficient to extract economically meaningful structure from modern "
       "high-frequency market data."))

    # ------------------------------------------------------- references ---
    A(("h1", "References"))
    for ref in [
        "Andersen, T. G., Bollerslev, T., Diebold, F. X., & Vega, C. (2003). "
        "Micro effects of macro announcements: Real-time price discovery in "
        "foreign exchange. American Economic Review, 93(1), 38–62.",
        "Ederington, L. H., & Lee, J. H. (1993). How markets process "
        "information: News releases and volatility. Journal of Finance, 48(4), "
        "1161–1191.",
        "Hagan, M. T., Demuth, H. B., Beale, M. H., & De Jesús, O. (2014). "
        "Neural Network Design (2nd ed.). Martin Hagan.",
        "Kohonen, T. (1990). The self-organizing map. Proceedings of the IEEE, "
        "78(9), 1464–1480.",
        "MacKinlay, A. C. (1997). Event studies in economics and finance. "
        "Journal of Economic Literature, 35(1), 13–39.",
        "Waibel, A., Hanazawa, T., Hinton, G., Shikano, K., & Lang, K. J. "
        "(1989). Phoneme recognition using time-delay neural networks. IEEE "
        "Transactions on Acoustics, Speech, and Signal Processing, 37(3), "
        "328–339.",
    ]:
        A(("ref", ref))
    return items


def build():
    n = load_numbers()
    items = body_text(n)
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Georgia"
    style.font.size = Pt(10.5)

    words = 0
    for item in items:
        kind, payload = item[0], item[1]
        if kind == "title":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(payload)
            run.bold = True
            run.font.size = Pt(15)
        elif kind == "subtitle":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(payload)
            run.italic = True
            run.font.size = Pt(9.5)
        elif kind == "h1":
            doc.add_heading(payload, level=1)
        elif kind == "p":
            doc.add_paragraph(payload)
            words += len(payload.split())
        elif kind == "ref":
            p = doc.add_paragraph(payload)
            p.paragraph_format.left_indent = Inches(0.3)
            p.paragraph_format.first_line_indent = Inches(-0.3)
        elif kind == "fig":
            fig_path = C.FIG_DIR / payload
            if fig_path.exists():
                doc.add_picture(str(fig_path), width=Inches(item[2]))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif kind == "caption":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(payload)
            run.italic = True
            run.font.size = Pt(9)

    doc.save(OUT)
    print(f"saved {OUT}")
    print(f"body word count (excluding figures, captions, references): {words}")
    if words < 2000:
        print("WARNING: below the 2000-word requirement!")


if __name__ == "__main__":
    build()
