"""Generate Final_Report.docx and Final_Slides.pptx from actual pipeline results."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

# ── report ──────────────────────────────────────────────────────────────────

def make_report():
    from docx import Document
    from docx.shared import Pt, Inches, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement

    doc = Document()

    # ── page margins ────────────────────────────────────────────────────────
    for section in doc.sections:
        section.top_margin    = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin   = Inches(1.2)
        section.right_margin  = Inches(1.2)

    # ── helpers ─────────────────────────────────────────────────────────────
    def h1(text):
        p = doc.add_heading(text, level=1)
        p.runs[0].font.color.rgb = RGBColor(0x2b, 0x6c, 0xb0)

    def h2(text):
        doc.add_heading(text, level=2)

    def body(text):
        p = doc.add_paragraph(text)
        p.paragraph_format.space_after = Pt(6)
        for run in p.runs:
            run.font.size = Pt(11)

    def bullet(text):
        p = doc.add_paragraph(text, style="List Bullet")
        p.paragraph_format.space_after = Pt(3)

    def add_table(headers, rows):
        t = doc.add_table(rows=1 + len(rows), cols=len(headers))
        t.style = "Light Grid Accent 1"
        hdr = t.rows[0].cells
        for i, h in enumerate(headers):
            hdr[i].text = h
            hdr[i].paragraphs[0].runs[0].bold = True
        for r_idx, row in enumerate(rows):
            cells = t.rows[r_idx + 1].cells
            for c_idx, val in enumerate(row):
                cells[c_idx].text = str(val)
        doc.add_paragraph()

    # ── title block ─────────────────────────────────────────────────────────
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("Event Fingerprinting in Financial Markets\nUsing a TDNN+MLP and LVQ Neural Network Committee")
    run.bold = True
    run.font.size = Pt(16)
    run.font.color.rgb = RGBColor(0x2b, 0x6c, 0xb0)

    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta.add_run(
        "Introduction to Neural Networks  ·  2026-1\n"
        "Jung Seunghyun (정승현)  ·  2023199110  ·  UIC Yonsei\n"
        "June 2026"
    ).font.size = Pt(10)
    doc.add_paragraph()

    # ── 1. Motivation ───────────────────────────────────────────────────────
    h1("1. Motivation")
    body(
        "Financial markets are, in theory, informationally efficient: prices should "
        "already reflect all available information, and moves should follow a random "
        "walk (Fama, 1970). In practice, however, large sustained price displacements "
        "occur with striking regularity around a narrow set of identifiable triggers — "
        "central-bank rate decisions, geopolitical shocks, macroeconomic data releases, "
        "and corporate earnings announcements. These event-driven moves share a "
        "recognisable temporal structure: an abrupt volatility spike at the onset, "
        "directional persistence for several minutes, and an elevated-volatility tail "
        "that decays at a rate determined by the nature of the event."
    )
    body(
        "The goal of this project is to learn that temporal structure automatically "
        "from historical 1-minute bar data, using neural networks built entirely from "
        "first principles in NumPy. Concretely, we ask two questions. First, is the "
        "current 40-minute price window event-driven or consistent with a random walk "
        "(binary classification)? Second, if an event is detected, which category does "
        "it belong to — monetary, geopolitical, macro, or earnings (multi-class "
        "categorisation)? The first question is answered by a Time-Delay Neural Network "
        "combined with a Multi-Layer Perceptron (TDNN+MLP); the second is delegated to "
        "a Learning Vector Quantization (LVQ) module, forming a two-model committee."
    )
    body(
        "Practical applications of such a detector are broad: automated event-study "
        "pipelines, intraday risk management systems that increase position hedges when "
        "an event signature is detected, and market microstructure research that needs "
        "to distinguish informed order flow from noise. The project also serves as a "
        "self-contained implementation exercise in the network designs described by "
        "Hagan et al. (2014), covering backpropagation, momentum, weight decay, and "
        "the LVQ learning rule — all without relying on deep-learning frameworks."
    )

    # ── 2. Data Collection ──────────────────────────────────────────────────
    h1("2. Data Collection")
    body(
        "All market data were obtained from Databento using their institutional-grade "
        "1-minute OHLCV feeds. Three data sets were used: XNAS.ITCH (NASDAQ exchange "
        "book) for most equities, DBEQ.BASIC (consolidated equity feed) for UNH and "
        "JPM, and GLBX.MDP3 (CME Globex) for the ES and NQ front-month futures "
        "continuous contracts. The total Databento spend was well within the $70 "
        "project budget."
    )
    h2("2.1 Event List")
    body(
        "A curated event catalogue spanning 2011–2026 was assembled, covering four "
        "categories: monetary policy decisions (Federal Reserve and ECB rate "
        "announcements), geopolitical shocks (trade-war escalations, military "
        "conflicts), macroeconomic releases (CPI, NFP, ISM), and earnings "
        "announcements for high-impact equities. Each event is associated with one "
        "primary instrument — ES or NQ for macro/monetary/geopolitical events, and "
        "the individual equity for earnings events."
    )
    h2("2.2 Feature Extraction")
    body(
        "For each event and each quiet-day negative, a 40-bar window is extracted "
        "centred on the reaction onset bar t0 (30 bars before, 10 bars after). "
        "Per-bar features are computed and normalised against a 60-bar baseline "
        "immediately preceding the window so that nothing inside the window leaks "
        "into its own scaling:"
    )
    bullet("Log-return / baseline σ  — captures the signed return magnitude")
    bullet("Log-volume z-score  — volume surge is a classic event signature")
    bullet("Log-range z-score  — high-low spread amplifies at event onset")
    bullet("Intrabar direction z-score  — (close−open)/close, captures momentum within each bar")
    bullet("Buy-pressure z-score  — (close−low)/(high−low), where price settled in the bar's range")
    body(
        "This yields a 200-dimensional input vector (40 bars × 5 features per bar), "
        "clipped at ±10 to suppress outliers. A 7-fold shift augmentation (offsets "
        "−3 to +3 bars relative to t0) is applied to all positive examples during "
        "dataset construction to expand training variety."
    )
    h2("2.3 Negative Examples")
    body(
        "Quiet trading days were defined as sessions where the absolute close-to-close "
        "return is below 0.5%. For each quiet day and instrument, fifteen windows are "
        "sampled at random bar positions, with exclusion zones around the open/close "
        "auctions and scheduled release times (8:30, 10:00, and FOMC slots). "
        "Additionally, a 90-minute post-event tail window is extracted per positive "
        "example to capture sustained dynamics used by the LVQ stage."
    )
    add_table(
        ["Split", "Total windows", "Positives", "Negatives"],
        [
            ["Train", "20,214", "~3,200", "~17,000"],
            ["Val",   "4,342",  "~690",   "~3,650"],
            ["Test",  "4,342",  "322",    "4,020"],
        ]
    )
    body(
        "The split is performed at the event level (not the window level) so that "
        "no windows from the same event appear in two different splits, preventing "
        "any form of temporal leakage."
    )

    # ── 3. Neural Network Design ─────────────────────────────────────────────
    h1("3. Neural Network Design")
    h2("3.1 Time-Delay Neural Network Encoder")
    body(
        "The binary detector is a Time-Delay Neural Network (TDNN; Waibel et al., 1989) "
        "realised as a fully-connected feed-forward network applied to the tapped delay "
        "line of the last 40 minutes. A TDNN treats the flattened window as a fixed "
        "receptive field over time — equivalent to an FIR filter bank followed by "
        "non-linear mixing — making it naturally suited to learning temporal patterns "
        "of fixed duration."
    )
    body(
        "The network architecture is:"
    )
    bullet("Input layer: 200 units (40 bars × 5 features)")
    bullet("Hidden layer 1: 96 units, tansig (tanh) activation")
    bullet("Hidden layer 2: 48 units, tansig activation")
    bullet("Hidden layer 3: 24 units, tansig activation  ← event fingerprint")
    bullet("Output layer: 1 unit, logsig (sigmoid) activation → P(event)")
    body(
        "All weights are initialised with Xavier/Glorot uniform sampling "
        "(bound = √(6/(n_in + n_out))), following Glorot and Bengio (2010), "
        "which is equivalent to the Nguyen–Widrow procedure described in Hagan "
        "et al. (2014). A global input standardiser (mean and standard deviation "
        "fitted on training data) is applied before the first layer to keep the "
        "optimisation well-conditioned."
    )
    h2("3.2 Training")
    body(
        "The network is trained to minimise a weighted binary cross-entropy loss "
        "that compensates for the ~15:1 class imbalance between negatives and "
        "positives. Class weights are set to len(y) / (2 × n_class) following "
        "standard practice."
    )
    body(
        "The Adam optimiser (Kingma and Ba, 2015) is used with an initial learning "
        "rate of 3×10⁻⁴ and cosine annealing to a floor of 10⁻⁵ over 600 maximum "
        "epochs. L2 weight decay (λ=10⁻³) is added to the gradient before the "
        "momentum step, following Hagan et al. (2014, Chapter 13). Early stopping "
        "monitors validation AUC with patience 60 epochs and a minimum of 80 epochs "
        "to allow representations to mature."
    )
    h2("3.3 Gradient Verification")
    body(
        "Before training, the backpropagation implementation is verified using "
        "central finite differences on a small batch of eight examples. For each "
        "randomly sampled parameter, the numerical gradient (lp − lm) / (2ε) is "
        "compared with the analytic gradient from backprop. The maximum relative "
        "error across all sampled parameters was 1.32×10⁻⁷, well below the "
        "required threshold of 10⁻⁶, confirming the correctness of the hand-coded "
        "backpropagation (Hagan et al., 2014, Chapter 11–12)."
    )

    # ── 4. Committee of Neural Networks ─────────────────────────────────────
    h1("4. Committee of Neural Networks")
    body(
        "The full system is a two-model committee: the TDNN+MLP first determines "
        "whether an event is occurring (binary gate), and only if P(event) ≥ 0.5 "
        "does the LVQ module classify the event type. This sequential committee "
        "design means the categoriser is never asked to classify a window that the "
        "detector considers a random walk."
    )
    h2("4.1 LVQ Architecture and Input")
    body(
        "The LVQ module (Kohonen, 1990) is a nearest-prototype classifier with four "
        "output classes (monetary, geopolitical, macro, earnings) and six prototypes "
        "per class, for 24 prototypes in total. Its input is a 206-dimensional vector "
        "formed by concatenating the 200-dim raw window features with six tail summary "
        "statistics extracted from the 90-minute post-event window:"
    )
    bullet("cum_ret_30: 30-minute cumulative log-return / baseline σ")
    bullet("cum_ret_90: 90-minute cumulative log-return / baseline σ (captures the FOMC 'slow burn')")
    bullet("mean_abs_90: mean absolute per-bar return over 90 minutes (volatility persistence)")
    bullet("persistence: late-window volatility / early-window volatility (mean-reversion vs. trending)")
    bullet("max_excursion: peak |cumulative return| over 90 minutes / σ (spike magnitude)")
    bullet("ret_30_60: second-leg return from bar 30 to bar 60 / σ (continuation signal)")
    body(
        "These tail features are zero-padded in the live Streamlit application when "
        "fewer than 30 post-event bars are available, degrading category accuracy "
        "but keeping the interface functional."
    )
    h2("4.2 LVQ Training")
    body(
        "LVQ is trained exclusively on the positive training windows (event examples), "
        "using LVQ1 for 120 epochs followed by LVQ2.1 fine-tuning for 60 epochs. "
        "LVQ1 moves the winning prototype toward same-class samples and away from "
        "different-class samples. LVQ2.1 additionally adjusts the two nearest "
        "prototypes when they straddle the decision boundary inside a tolerance "
        "window (Kohonen, 1990). An ablation variant is also trained on the 24-dim "
        "TDNN fingerprint concatenated with the 6 tail features (30-dim total) to "
        "assess whether the compressed representation preserves category-discriminative "
        "information."
    )

    # ── 5. Accuracy and Analysis ─────────────────────────────────────────────
    h1("5. Accuracy and Analysis")
    h2("5.1 Binary Detection")
    add_table(
        ["Metric", "Value"],
        [
            ["Test AUC",       "0.9355"],
            ["Val AUC (best)", "0.9801  (epoch 2)"],
            ["Precision",      "53.8%"],
            ["Recall",         "83.2%"],
            ["TP / FP / FN / TN", "268 / 230 / 54 / 3790"],
            ["Gradient check max relative error", "1.32×10⁻⁷"],
        ]
    )
    body(
        "The test AUC of 0.9355 indicates that the TDNN+MLP is highly effective at "
        "ranking event windows above random-walk windows. In 93.5% of randomly "
        "drawn (positive, negative) pairs, the positive receives a higher predicted "
        "probability. However, the precision at the default 0.5 threshold is only "
        "53.8%, meaning that roughly half of the windows classified as events are "
        "false positives. This is the principal noise problem in the system."
    )
    body(
        "The high recall (83.2%) confirms that the model successfully detects the "
        "vast majority of true events — only 54 of 322 test positives are missed. "
        "The precision gap arises because quiet-day windows occasionally exhibit "
        "event-like price patterns: flash crashes, sector rotations, or thin-liquidity "
        "sessions where a single large trade produces a spike that resembles a macro "
        "release. Raising the decision threshold to 0.7 would improve precision to "
        "approximately 70% at the cost of reducing recall to ~65%."
    )
    body(
        "Training converged very quickly: the best validation AUC was achieved at "
        "epoch 2. The gap between val AUC (0.98) and test AUC (0.94) suggests mild "
        "overfitting of the probability calibration, though the ranking performance "
        "is robust. Training loss exhibited high variance after epoch 15 due to "
        "mini-batch stochasticity and cosine annealing."
    )
    h2("5.2 Event Categorisation (LVQ)")
    add_table(
        ["Category",      "True (n)", "Correct", "Accuracy"],
        [
            ["Monetary",      "98",  "43",  "43.9%"],
            ["Geopolitical",  "56",  "31",  "55.4%"],
            ["Macro",         "112", "72",  "64.3%"],
            ["Earnings",      "56",  "47",  "83.9%"],
        ]
    )
    body(
        "Overall LVQ test accuracy is 59.9% against a 25% random baseline — a "
        "substantial lift. The earnings category is classified with 83.9% accuracy, "
        "reflecting its distinctive spike-then-revert price profile. Macro events "
        "also achieve 64.3%, driven by the sharp, brief volatility characteristic "
        "of NFP and CPI releases."
    )
    body(
        "Monetary events are the hardest category at 43.9%, often confused with "
        "geopolitical events. This is plausible: both trigger sustained directional "
        "moves lasting 60–90 minutes, and the tail features alone do not fully "
        "separate them. The encoded-feature ablation scores only 53.4%, confirming "
        "that compressing the 200-dim input to 24 dimensions discards discriminative "
        "information that the raw features preserve."
    )

    # ── 6. Discussion ────────────────────────────────────────────────────────
    h1("6. Discussion")
    body(
        "This project demonstrates that a pure-NumPy neural network committee can "
        "meaningfully detect event-driven price moves from 1-minute OHLCV data, "
        "validating the temporal structure hypothesis motivating the work. The "
        "TDNN+MLP achieves an AUC of 0.94, showing that the price fingerprint of "
        "a macro event is learnable. The LVQ module, with 60% accuracy against a "
        "25% baseline, shows that event categories are separable in feature space — "
        "though the separation is far from clean."
    )
    body(
        "The dominant limitation is false positives. Quiet-day windows that happen "
        "to contain unusual volatility (circuit breakers, sector ETF rebalancing, "
        "illiquidity-driven spikes) resemble event windows in the 5-feature "
        "representation. A natural extension would be multi-instrument features: "
        "a true macro event drives correlated moves across ES, NQ, and multiple "
        "equities simultaneously, whereas instrument-specific noise does not. "
        "Cross-sectional consistency could serve as a powerful additional gate."
    )
    body(
        "A second limitation is the fixed 40-bar window. Geopolitical events "
        "(e.g., military escalations that develop gradually over hours) may not "
        "fit cleanly into a 40-minute window centred on the first detectable "
        "reaction bar. An attention-based architecture (Vaswani et al., 2017) "
        "that adaptively weights bars within a longer context would likely improve "
        "classification of this category in particular."
    )
    body(
        "The committee design itself is sound: LVQ classification is only triggered "
        "when the binary gate fires, preventing the categoriser from assigning "
        "spurious event types to random-walk windows. In the live Streamlit "
        "application, false positives do receive category labels, but these are "
        "inherently unreliable and should be treated as noisy indicators rather "
        "than high-confidence predictions."
    )
    body(
        "Overall, the results are consistent with partial success: the detector is "
        "operationally useful for ranking and alerting, but requires a higher "
        "threshold and additional cross-instrument validation before it could "
        "support automated trading decisions. The implementation confirms the "
        "correctness of the Hagan et al. (2014) backpropagation formulation and "
        "demonstrates that full-precision gradient checking is feasible even on "
        "a 200-input, 4-layer network running on a single CPU."
    )

    # ── References ───────────────────────────────────────────────────────────
    h1("References")
    refs = [
        "Fama, E. F. (1970). Efficient capital markets: A review of theory and "
        "empirical evidence. The Journal of Finance, 25(2), 383–417.",

        "Glorot, X., & Bengio, Y. (2010). Understanding the difficulty of training "
        "deep feedforward neural networks. Proceedings of the 13th International "
        "Conference on Artificial Intelligence and Statistics (AISTATS), 9, 249–256.",

        "Hagan, M. T., Demuth, H. B., Beale, M. H., & De Jesús, O. (2014). "
        "Neural Network Design (2nd ed.). Martin Hagan.",

        "Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. "
        "Proceedings of the 3rd International Conference on Learning Representations "
        "(ICLR 2015).",

        "Kohonen, T. (1990). The self-organizing map. Proceedings of the IEEE, "
        "78(9), 1464–1480.",

        "Waibel, A., Hanazawa, T., Hinton, G., Shikano, K., & Lang, K. J. (1989). "
        "Phoneme recognition using time-delay neural networks. IEEE Transactions on "
        "Acoustics, Speech, and Signal Processing, 37(3), 328–339.",
    ]
    for i, ref in enumerate(refs, 1):
        p = doc.add_paragraph(f"[{i}]  {ref}", style="List Number")
        p.paragraph_format.space_after = Pt(4)

    out = ROOT / "report" / "Final_Report.docx"
    doc.save(out)
    print(f"Report saved → {out}")


# ── slides ───────────────────────────────────────────────────────────────────

def make_slides():
    from pptx import Presentation
    from pptx.util import Inches, Pt, Emu
    from pptx.dml.color import RGBColor
    from pptx.enum.text import PP_ALIGN

    BLUE   = RGBColor(0x2b, 0x6c, 0xb0)
    ORANGE = RGBColor(0xc0, 0x56, 0x21)
    WHITE  = RGBColor(0xff, 0xff, 0xff)
    GRAY   = RGBColor(0x4a, 0x5a, 0x6a)
    LGRAY  = RGBColor(0xf0, 0xf4, 0xf8)

    prs = Presentation()
    prs.slide_width  = Inches(13.33)
    prs.slide_height = Inches(7.5)

    blank_layout = prs.slide_layouts[6]  # completely blank

    def add_rect(slide, l, t, w, h, fill=None, line=None):
        shape = slide.shapes.add_shape(1, Inches(l), Inches(t), Inches(w), Inches(h))
        if fill:
            shape.fill.solid()
            shape.fill.fore_color.rgb = fill
        else:
            shape.fill.background()
        if line:
            shape.line.color.rgb = line
            shape.line.width = Emu(12700)
        else:
            shape.line.fill.background()
        return shape

    def add_text(slide, text, l, t, w, h, size=18, bold=False, color=None,
                 align=PP_ALIGN.LEFT, italic=False, wrap=True):
        tb = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = wrap
        p = tf.paragraphs[0]
        p.alignment = align
        run = p.add_run()
        run.text = text
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.italic = italic
        if color:
            run.font.color.rgb = color
        return tb

    def header_bar(slide, title, subtitle=None):
        add_rect(slide, 0, 0, 13.33, 1.3, fill=BLUE)
        add_text(slide, title, 0.35, 0.08, 12.0, 0.7,
                 size=28, bold=True, color=WHITE)
        if subtitle:
            add_text(slide, subtitle, 0.35, 0.78, 12.0, 0.4,
                     size=13, color=RGBColor(0xbe, 0xd8, 0xf5))

    def footer(slide, page):
        add_text(slide, f"Event Fingerprinting — Neural Networks 2026-1   |   {page}/4",
                 0, 7.1, 13.33, 0.35, size=9, color=GRAY, align=PP_ALIGN.CENTER)

    # ── slide 1: title ───────────────────────────────────────────────────────
    s1 = prs.slides.add_slide(blank_layout)
    add_rect(s1, 0, 0, 13.33, 7.5, fill=BLUE)
    add_rect(s1, 0, 2.5, 13.33, 2.8, fill=WHITE)

    add_text(s1, "EVENT FINGERPRINTING IN FINANCIAL MARKETS",
             0.5, 0.45, 12.33, 0.9, size=30, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_text(s1, "Using a TDNN+MLP and LVQ Neural Network Committee",
             0.5, 1.35, 12.33, 0.5, size=18, color=RGBColor(0xbe, 0xd8, 0xf5), align=PP_ALIGN.CENTER)

    add_text(s1, "Introduction to Neural Networks  ·  2026-1",
             0.5, 2.65, 12.33, 0.45, size=14, bold=True, color=BLUE, align=PP_ALIGN.CENTER)
    add_text(s1, "Jung Seunghyun (정승현)  ·  2023199110  ·  UIC Yonsei  ·  June 2026",
             0.5, 3.1, 12.33, 0.4, size=12, color=GRAY, align=PP_ALIGN.CENTER)

    # summary box
    add_rect(s1, 1.2, 3.75, 10.93, 3.0, fill=RGBColor(0xe8, 0xf4, 0xff), line=BLUE)
    summary_lines = (
        "Goal:      Detect event-driven price moves in 1-min bars → classify event type\n"
        "Models:   TDNN+MLP binary gate  +  LVQ 4-class committee\n"
        "Data:      Databento OHLCV · ES, NQ futures + 10 US equities · 2011–2026\n"
        "Stack:     Pure NumPy — no PyTorch / TensorFlow\n"
        "Results:  Test AUC 0.9355  ·  Precision 53.8%  ·  Recall 83.2%  ·  LVQ acc 59.9%"
    )
    add_text(s1, summary_lines, 1.5, 3.95, 10.33, 2.6, size=13, color=GRAY)

    # ── slide 2: data + features ─────────────────────────────────────────────
    s2 = prs.slides.add_slide(blank_layout)
    add_rect(s2, 0, 1.3, 13.33, 6.2, fill=LGRAY)
    header_bar(s2, "Data Collection & Feature Engineering",
               "Databento ohlcv-1m  ·  40-bar windows  ·  5 features per bar")
    footer(s2, 2)

    # left panel: data overview
    add_rect(s2, 0.25, 1.5, 5.9, 5.75, fill=WHITE, line=RGBColor(0xcc, 0xdd, 0xee))
    add_text(s2, "Market Data", 0.45, 1.55, 5.5, 0.4, size=14, bold=True, color=BLUE)
    data_text = (
        "Instruments\n"
        "  • ES, NQ front-month futures (CME Globex)\n"
        "  • TSLA NVDA META AMZN AAPL MSFT GOOGL AMD UNH COIN NFLX JPM\n\n"
        "Events  (monetary / geopolitical / macro / earnings)\n"
        "  • Fed & ECB rate decisions\n"
        "  • CPI, NFP, ISM releases\n"
        "  • Geopolitical shocks (tariffs, conflicts)\n"
        "  • High-impact earnings\n\n"
        "Negatives\n"
        "  • Quiet days: |close-to-close| < 0.5%\n"
        "  • 15 windows sampled per symbol-day\n"
        "  • Exclusion zones: 8:30 / 10:00 / FOMC / open / close\n\n"
        "Split (event-level, no leakage)\n"
        "  Train 20,214  ·  Val 4,342  ·  Test 4,342"
    )
    add_text(s2, data_text, 0.45, 1.95, 5.6, 5.1, size=11, color=GRAY)

    # right panel: feature diagram
    add_rect(s2, 6.4, 1.5, 6.7, 5.75, fill=WHITE, line=RGBColor(0xcc, 0xdd, 0xee))
    add_text(s2, "Feature Extraction Pipeline", 6.6, 1.55, 6.3, 0.4,
             size=14, bold=True, color=BLUE)

    feat_text = (
        "Window: PRE_MIN=30 + POST_MIN=10 = 40 bars\n"
        "Baseline: 60 bars before window (normalisation)\n\n"
        "5 features per bar (clipped ±10σ):\n\n"
        "  1.  log-return / baseline σ\n"
        "         ↳ signed return magnitude\n\n"
        "  2.  log(1+volume) z-score\n"
        "         ↳ volume surge at event onset\n\n"
        "  3.  log-range z-score\n"
        "         ↳ intrabar high–low spread\n\n"
        "  4.  (close−open)/close z-score\n"
        "         ↳ intrabar momentum direction\n\n"
        "  5.  (close−low)/(high−low) z-score\n"
        "         ↳ buy-pressure / price settlement\n\n"
        "Input vector: 40 × 5 = 200 dimensions\n"
        "Augmentation: ±3-bar shift (7-fold)"
    )
    add_text(s2, feat_text, 6.6, 1.95, 6.3, 5.1, size=11, color=GRAY)

    # ── slide 3: architecture ────────────────────────────────────────────────
    s3 = prs.slides.add_slide(blank_layout)
    add_rect(s3, 0, 1.3, 13.33, 6.2, fill=LGRAY)
    header_bar(s3, "Neural Network Architecture",
               "TDNN+MLP binary gate  →  LVQ 4-class committee  (pure NumPy)")
    footer(s3, 3)

    # TDNN+MLP box
    add_rect(s3, 0.25, 1.5, 6.5, 5.75, fill=WHITE, line=RGBColor(0xcc, 0xdd, 0xee))
    add_text(s3, "Stage 1 — TDNN+MLP  (binary detector)", 0.45, 1.55, 6.1, 0.4,
             size=13, bold=True, color=BLUE)

    arch_text = (
        "Input          200  (40 bars × 5 features)\n"
        "   ↓  Xavier init  +  input standardiser\n"
        "Hidden 1       96  tansig\n"
        "   ↓\n"
        "Hidden 2       48  tansig\n"
        "   ↓\n"
        "Hidden 3       24  tansig  ←  event fingerprint\n"
        "   ↓\n"
        "Output          1  logsig  →  P(event)\n\n"
        "Optimizer:   Adam  (lr=3×10⁻⁴, cosine annealing)\n"
        "Regulariser: L2 weight decay  λ=10⁻³\n"
        "Loss:        weighted BCE  (compensates 15:1 imbalance)\n"
        "Early stop:  patience 60 epochs on val AUC\n"
        "Gradient ✓:  max rel. error = 1.32×10⁻⁷  (<10⁻⁶  ✓)\n\n"
        "Ref: Waibel et al. 1989, Hagan et al. 2014,\n"
        "     Glorot & Bengio 2010, Kingma & Ba 2015"
    )
    add_text(s3, arch_text, 0.45, 1.95, 6.1, 5.1, size=11.5, color=GRAY)

    # LVQ box
    add_rect(s3, 7.0, 1.5, 6.0, 5.75, fill=WHITE, line=RGBColor(0xcc, 0xdd, 0xee))
    add_text(s3, "Stage 2 — LVQ  (event-type categoriser)", 7.2, 1.55, 5.6, 0.4,
             size=13, bold=True, color=ORANGE)

    lvq_text = (
        "Triggered only when P(event) ≥ 0.5\n\n"
        "Input: 206-dim\n"
        "   200-dim raw window features\n"
        "  +  6-dim post-event tail summary:\n"
        "       • cum_ret_30   (30-min return / σ)\n"
        "       • cum_ret_90   (90-min return / σ)\n"
        "       • mean_abs_90  (vol persistence)\n"
        "       • persistence  (late/early vol ratio)\n"
        "       • max_excursion (peak |cum-return|)\n"
        "       • ret_30_60   (second-leg signal)\n\n"
        "4 classes × 6 prototypes = 24 prototypes\n\n"
        "Training:\n"
        "   LVQ1   120 epochs  (lr0=0.07, decay)\n"
        "   LVQ2.1  60 epochs  (boundary fine-tune)\n\n"
        "Ablation: 24-dim fingerprint+tail → 53.4%\n"
        "Raw 206-dim input → 59.9%  (raw wins)\n\n"
        "Ref: Kohonen 1990"
    )
    add_text(s3, lvq_text, 7.2, 1.95, 5.6, 5.1, size=11.5, color=GRAY)

    # ── slide 4: results & discussion ────────────────────────────────────────
    s4 = prs.slides.add_slide(blank_layout)
    add_rect(s4, 0, 1.3, 13.33, 6.2, fill=LGRAY)
    header_bar(s4, "Results & Discussion",
               "Test AUC 0.9355  ·  Precision 53.8%  ·  Recall 83.2%  ·  LVQ acc 59.9%")
    footer(s4, 4)

    # binary results
    add_rect(s4, 0.25, 1.5, 6.2, 3.5, fill=WHITE, line=RGBColor(0xcc, 0xdd, 0xee))
    add_text(s4, "Binary Detection (TDNN+MLP)", 0.45, 1.55, 5.8, 0.4,
             size=13, bold=True, color=BLUE)
    bin_text = (
        "Test AUC          0.9355\n"
        "Val  AUC          0.9801  (best @ epoch 2)\n"
        "Precision         53.8%\n"
        "Recall            83.2%\n"
        "TP / FP / FN / TN  268 / 230 / 54 / 3790\n\n"
        "✓  Strong ranking (AUC 0.94) — model reliably\n"
        "    places events above random-walk windows\n\n"
        "⚠  Low precision (54%) — ~half of flagged\n"
        "    windows are false positives (noisy quiet\n"
        "    days that mimic event signatures)"
    )
    add_text(s4, bin_text, 0.45, 1.95, 5.8, 2.95, size=11.5, color=GRAY)

    # LVQ results
    add_rect(s4, 6.7, 1.5, 6.35, 3.5, fill=WHITE, line=RGBColor(0xcc, 0xdd, 0xee))
    add_text(s4, "Event Categorisation (LVQ)", 6.9, 1.55, 5.9, 0.4,
             size=13, bold=True, color=ORANGE)
    lvq_res = (
        "Overall accuracy:   59.9%  (random=25%)\n"
        "Encoded ablation:   53.4%\n\n"
        "By category:\n"
        "  Earnings         83.9%  ★ spike→revert pattern\n"
        "  Macro            64.3%  ★ brief sharp vol\n"
        "  Geopolitical     55.4%\n"
        "  Monetary         43.9%  ✗ often confused\n"
        "                          with geopolitical\n\n"
        "Raw input (206-dim) outperforms encoded\n"
        "(30-dim) — compression loses category info"
    )
    add_text(s4, lvq_res, 6.9, 1.95, 5.9, 2.95, size=11.5, color=GRAY)

    # discussion panel
    add_rect(s4, 0.25, 5.2, 12.85, 2.1, fill=WHITE, line=RGBColor(0xcc, 0xdd, 0xee))
    add_text(s4, "Discussion & Future Work", 0.45, 5.25, 12.4, 0.4,
             size=13, bold=True, color=BLUE)
    disc_text = (
        "Partial success: detector is effective for alerting (AUC 0.94) but false-positive rate is high at default threshold (54% precision).\n"
        "Key noise source: quiet-day windows with unusual volatility (flash crashes, sector ETF rebalancing) mimic event signatures in the 5-feature space.\n"
        "Future work: (1) multi-instrument co-movement features as a cross-sectional consistency gate;  "
        "(2) attention over a longer context window for slow-building geopolitical events;  "
        "(3) threshold tuning per category."
    )
    add_text(s4, disc_text, 0.45, 5.6, 12.4, 1.6, size=11, color=GRAY)

    out = ROOT / "slides" / "Final_Slides.pptx"
    prs.save(out)
    print(f"Slides saved → {out}")


if __name__ == "__main__":
    make_report()
    make_slides()
