# Stage 6 — Testing & final evaluation

The locked held-out evaluation was completed on 4 December 2026 using the Stage 5 frozen EfficientNet-B0 CE checkpoint, original split and MEL threshold 0.136720970. Results are preserved under `reports/`. The independent review recomputed metrics from saved predictions and matched frozen hashes with Stage 5. No new inference was performed in that review.

- Test: 1,452 images / 1,067 lesions; accuracy 84.30%, macro-F1 70.91%, balanced accuracy 71.80%.
- MEL alert: recall 77.22%, precision 54.94%; joint target not met.
- Unit tests 5/5; backend functional tests 10/10. Warm CPU median 45.96 ms, p95 55.68 ms; not full UI latency.
- Manual UI evidence (4 December 2026): launch, warnings, model loading, seven scores, prediction and Grad-CAM observed; PDF rejection shown; oversized/corrupt rejection user-confirmed. Local file-name comparison unchanged; external logs/temp storage not audited. Ten warm runs reportedly completed in about one second each; exact UI median/p95 not measured. Separate PNG and synthetic OOD runs remain undocumented. See `UI_Acceptance_Checklist.csv` and `ui_evidence/`.

## Files
- `DermaVision_Stage6_Testing.ipynb`: code-only reproducibility copy; identical duplicate images are accepted only if hashes match. Save the executed Colab copy separately if available.
- `reports/`: original exports plus `independent_review.json`.
- `DermaVision_Stage6_Final_Report.docx`: evaluation report.

## Reproduction (do not rerun to tune)
Keep original source ZIP, artifacts, manifests and validation reports in `MyDrive/DermaVision`. Use saved completed predictions and unchanged frozen inputs. The notebook guards against repeated test inference. Do not delete the existing test completion marker or tune on test results. Use original HAM10000 only under applicable licensing.

Research and education only; not a diagnostic tool.
