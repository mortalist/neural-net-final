<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-06-12 | Updated: 2026-06-12 -->

# nn

## Purpose
Pure-NumPy neural network library implementing the two models used in the pipeline. Contains all NN primitives (layers, transfer functions, backprop, optimizers, gradient checking) plus the two high-level model classes: `TdnnMlp` (binary event detector) and `LVQ` (4-class event-type categorizer). No PyTorch, TensorFlow, or scikit-learn — this is a deliberate academic constraint.

## Key Files

| File | Description |
|------|-------------|
| `__init__.py` | Empty package marker |
| `core.py` | `Layer`, `Network`, `bce_loss`, `gradient_check` — foundational NN building blocks |
| `tdnn_mlp.py` | `TdnnMlp` — TDNN+MLP binary classifier wrapping `Network` with a fixed 4-layer architecture and input standardizer |
| `lvq.py` | `LVQ` — 4-class Learning Vector Quantization classifier with LVQ1 + LVQ2.1 training |

## For AI Agents

### Working In This Directory
- **No external ML libraries allowed.** All computation must use only `numpy`.
- After any change to `core.py`, rerun the gradient check via `train.py` or `test_smoke.py` and confirm max relative error `< 1e-6`.
- Architecture constants live in `tdnn_mlp.py`: `ARCH_SIZES = [None, 96, 48, 24, 1]`, `ARCH_TRANSFERS = ["tansig", "tansig", "tansig", "logsig"]`. The input dim defaults to 200 (`WINDOW * N_FEATURES`) but is set at construction time.
- The 24-dim activation of the third hidden layer (index `net.layers[-2]`) is the *event fingerprint* exposed via `TdnnMlp.encode()`.
- LVQ is trained on `[raw_window_features | tail_features]` (200+6 = 206 dims), not on the 24-dim encoded fingerprint — this distinction is an ablation discussed in the report.

### Testing Requirements
- `test_smoke.py` validates forward pass shapes and loss computation without data.
- Gradient check in `train.py` must pass `< 1e-6` before training proceeds.
- When modifying `Layer.backward()`, verify the central-difference check still passes on a small synthetic batch.

### Common Patterns
- `Layer.forward(A_prev)` caches `self.A_prev` and `self.A` for use in `backward()`.
- `Layer.backward(dA)` computes `dN = dA * df(A)` (sensitivity), stores `gW` and `gb`, returns `dA_prev`.
- `Network.step()` dispatches to either `sgd_momentum` or `adam` on each layer.
- Serialization: `Network.state()` → dict of numpy arrays → `np.savez()`; `Network.from_state()` reconstructs from that dict.
- Xavier/Glorot uniform init: `bound = sqrt(6 / (n_in + n_out))`.
- Adam uses bias-corrected moment estimates; per-layer `_t` counter tracks steps.

## Dependencies

### Internal
- `core.py` — imported by `tdnn_mlp.py` (`Network`, `bce_loss`)
- Used by: `src/train.py`, `src/evaluate.py`, `app/app.py`

### External
- `numpy` — the only dependency

<!-- MANUAL: Any manually added notes below this line are preserved on regeneration -->
