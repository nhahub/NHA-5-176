# DermaVision Stage 6 — Final test evidence

- Model: EfficientNet-B0 (cross-entropy), checkpoint SHA-256: 1bd51368617bd9d21f5a1fe5b19e8649e01022fc3796eb084b328bcb38e8cb46
- Frozen test: 1452 images, 1067 lesions; zero lesion overlap in original split audit.
- Frozen MEL threshold: 0.136720970 (chosen on validation; joint target was not met on validation).
- Test accuracy: 84.30%
- Test balanced accuracy: 71.80%
- Test macro-F1: 70.91%
- MEL alert recall: 77.22%; precision: 54.94%.
- Macro-F1 target ≥ 0.70: True
- MEL recall ≥ 0.80 at precision ≥ 0.40: False
- Per-class metrics and lesion-cluster bootstrap 95% recall CIs: test_classification_report.csv.
- Error analysis: test_errors.csv and error_pairs.csv.
- Backend checks: 10/10 passed (not UI verification).
- Warm backend median: 0.046s; p95: 0.056s, excluding Grad-CAM/UI.

## Remaining acceptance work
Execute the manual Streamlit checklist, inspect privacy/logging and Grad-CAM examples, record full UI latency, prepare the final report/slides and rehearse the demo. Do not retune on test outcomes. HAM10000 lacks Fitzpatrick skin-tone labels. Confidence is not validated OOD detection. Research only, not clinical diagnosis.
