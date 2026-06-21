<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-06-12 | Updated: 2026-06-12 -->

# report

## Purpose
Contains the final project report as a Word document. This is a deliverable artifact, not a pipeline output — it is hand-authored and references figures from `figures/` and metrics from `data/results.json`.

## Key Files

| File | Description |
|------|-------------|
| `Final_Report.docx` | Complete written report covering methodology, architecture, experiments, and results |

## For AI Agents

### Working In This Directory
- Do not regenerate or overwrite `Final_Report.docx` automatically — it is a hand-authored document.
- If asked to update report content, use `python-docx` to read and surgically edit specific sections rather than recreating the whole file.
- Metrics to reference when updating: load from `data/results.json` (AUC, precision, recall, LVQ accuracy, gradient check error).

### Testing Requirements
- Open in Microsoft Word or LibreOffice after any programmatic edit to verify formatting is intact.

## Dependencies

### Internal
- References figures from `figures/` and metrics from `data/results.json`

### External
- `python-docx` — programmatic Word document access

<!-- MANUAL: Any manually added notes below this line are preserved on regeneration -->
