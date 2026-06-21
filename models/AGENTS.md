<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-06-12 | Updated: 2026-06-12 -->

# models

## Purpose
Stores trained model weights as NumPy `.npz` archives. These files are the serialized outputs of `src/train.py` and are loaded by both `src/evaluate.py` and `app/app.py`. The directory is created automatically by `train.py` if it does not exist.

## Key Files

| File | Description |
|------|-------------|
| `tdnn_mlp.npz` | TDNN+MLP binary classifier weights: layer matrices `W0–W3`, biases `b0–b3`, transfer function names `t0–t3`, plus input scaler `x_mean` and `x_std` |
| `lvq.npz` | LVQ event-type classifier: prototype matrix `P` (shape `n_protos × dim`), `P_cls` (prototype class labels), `mu` and `sd` (input normalisation statistics), `n_classes`, `k` |

## For AI Agents

### Working In This Directory
- Do NOT commit these files — they are large binary artifacts reproducible by running `train.py`.
- Load via the class methods, never via raw `np.load` in application code: `TdnnMlp.load(path)` and `LVQ.load(path)`.
- If either file is missing, `app/app.py` will halt with an error message instructing the user to run `train.py`.
- Deleting and re-running `train.py` is safe; the scaler (`x_mean`, `x_std`) is refitted on training data each run.

### Testing Requirements
- After retraining, verify models load cleanly: `.venv\Scripts\python src\test_smoke.py`.
- Check that `data/results.json` reports `gradient_check_max_rel_err < 1e-6` after each training run.

### Common Patterns
- `TdnnMlp.save(path)` / `TdnnMlp.load(path)` in `src/nn/tdnn_mlp.py` handle serialization.
- `LVQ.save(path)` / `LVQ.load(path)` in `src/nn/lvq.py` handle serialization.
- Architecture stored implicitly in weight shapes: layer `i` has `W{i}` shape `(in, out)` and transfer `t{i}`.

## Dependencies

### Internal
- Written by: `src/train.py`
- Read by: `src/evaluate.py`, `app/app.py`
- Serialization logic: `src/nn/tdnn_mlp.py`, `src/nn/lvq.py`

<!-- MANUAL: Any manually added notes below this line are preserved on regeneration -->
