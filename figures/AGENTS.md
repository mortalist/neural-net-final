<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-06-12 | Updated: 2026-06-12 -->

# figures

## Purpose
Generated evaluation and diagnostic plots produced by `src/train.py` and `src/evaluate.py`. All files are PNG images created with matplotlib and saved at 150 dpi. The directory is created automatically by the pipeline scripts if absent.

## Key Files

| File | Description |
|------|-------------|
| `learning_curve.png` | Dual-axis plot of weighted BCE train loss and validation AUC vs. epoch, with a vertical dashed line at the best epoch (output of `train.py`) |
| `roc_test.png` | ROC curve on the held-out test set with AUC annotation (output of `evaluate.py`) |
| `lvq_confusion.png` | 4×4 confusion matrix for LVQ event-type classification on test positives (output of `evaluate.py`) |
| `fingerprints.png` | 2D PCA or t-SNE visualization of the 24-dim TDNN fingerprints colored by event category |
| `reaction_lag_hist.png` | Histogram of per-event market reaction lags in bars (output of `reaction_time.py`) |
| `replay_example.png` | Static screenshot of a representative Replay panel session |

## For AI Agents

### Working In This Directory
- Do NOT commit these files — they are regenerated outputs.
- Regenerate with: `train.py` (learning_curve.png) and `evaluate.py` (roc_test.png, lvq_confusion.png, fingerprints.png).
- If figures are stale after code changes, delete them and rerun the relevant pipeline stage.

### Testing Requirements
- Visual inspection required — open the PNG files to confirm plots render correctly after pipeline changes.

## Dependencies

### Internal
- Written by: `src/train.py` (learning_curve.png), `src/evaluate.py` (all others), `src/reaction_time.py` (reaction_lag_hist.png)
- Paths defined in `src/config.py` as `C.FIG_DIR`

### External
- `matplotlib` — all figure generation

<!-- MANUAL: Any manually added notes below this line are preserved on regeneration -->
