# DermaVision | Stage 5 (Research Implementation)

**DEPI — AI & Data Science track** · 7-class HAM10000 dermoscopy classification · **non-diagnostic research prototype**.

## What is implemented, and what is not yet proven

This repository implements the **source-code workflow** corresponding to approved Stage 1–4 designs: metadata audit; stratified lesion-group splitting; deterministic evaluation transforms; baseline CNN, ResNet50, EfficientNet-B0; shared trainer; CE/weighted CE/focal experiments; validation selection; a frozen-test command; lesion bootstrap intervals; model manifest with SHA-256; in-memory PNG/JPEG Streamlit UI; Grad-CAM and research warnings.

**Stage 5 submission layout:** preserve the original Drive artifacts, all trained model checkpoints, experiment configurations, validation reports, split manifest and audit, and Grad-CAM examples alongside this code and the 46-step notebook. Verify that all expected files are present after merging. Raw HAM10000 image files are not supplied in the recovered archive; obtain them separately under the applicable dataset terms. Stage 6 frozen held-out evaluation is complete; manual UI verification remains pending. See ../Stage_6_Testing/reports/.

### Recorded validation results
Selected EfficientNet-B0 CE: accuracy 83.79%, macro-F1 73.07%, balanced accuracy 72.40%, MEL recall 66.89%, precision 40.91%, threshold 0.136721. MEL target not met. Test set evaluated once under the frozen Stage 6 protocol; see ../Stage_6_Testing/reports/test_metrics.json.

### Run the included release locally
From this Stage_5_Implementation directory:
```bash
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```
The release manifest uses a checkpoint path relative to the manifest; the loader supports relative and absolute paths. Original Colab manifest retained as `artifacts/release.colab.original.json`. Checkpoint hash verified during packaging; live app execution was not re-tested. Use public research samples only.

### Colab
Copy `DermaVision_Stage5_Implementation.zip` to `MyDrive/DermaVision` together with original run artifacts if reusing runs. Open `notebooks/DermaVision_Stage5_Complete.ipynb`. Original Colab source ZIP is unchanged. Full training requires GPU and public dataset access.

## Team ownership (each contributor works on a different branch)

| Member | Branch | Owned files / evidence |
|---|---|---|
| Menna | `feature/menna-data` | `src/dermavision/data.py`; metadata counts, `splits.csv`, `.audit.json`, EDA; demonstrate zero `lesion_id` overlap |
| Ahmed Khaled | `feature/ahmed-models` | `src/dermavision/models.py`, baseline and ResNet50 runs, checkpoints, curves, configs |
| Arwa | `feature/arwa-efficientnet` | EfficientNet-B0 and CE/weighted/focal comparison; train augmentations; rare-class/imbalance findings |
| Fatma Mahmoud | `feature/fatma-evaluation-app` | `evaluation.py`, `explainability.py`, `uploads.py`, `app/streamlit_app.py`; comparison table; Grad-CAM samples |
| Omar Ayman | `feature/omar-integration` | `training.py`, `release.py`, `scripts.py`, README/tests, common configuration, PR merging, frozen model release |

**Shared-file collision rule:** Omar owns trainer contracts; Ahmed owns model factory; Arwa changes experiment configurations rather than trainer internals; Fatma owns evaluation and UI. Request reviews before merging. Fatma and Omar jointly review UI integration.

## Requirements
- Python 3.10–3.12 recommended; compatible PyTorch and torchvision pairing required. Run GPU training on Colab if local hardware is insufficient.
- HAM10000 official metadata CSV (`HAM10000_metadata.csv`) and the corresponding image files under one root (recursive scan). **Check dataset terms and licensing yourself**; don't commit images.
- CUDA GPU preferred for three-model training. First pretrained run downloads official ImageNet weights, requires Internet.

## Quickstart

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
pytest -q
```

Place `HAM10000_metadata.csv` in `data/` and HAM10000 images (often in `HAM10000_images_part_1` and `HAM10000_images_part_2`) under `data/images/`.

```bash
# 1 — metadata, RGB decode, grouped split, saved SHA/audit
python scripts.py prepare --metadata data/HAM10000_metadata.csv --images data/images --out data/manifests/splits.csv

# 2 — reproducible controls and models (on GPU if possible)
python scripts.py train --metadata data/HAM10000_metadata.csv --images data/images --model baseline --loss ce --epochs 15 --out artifacts/baseline_ce
python scripts.py train --metadata data/HAM10000_metadata.csv --images data/images --model resnet50 --loss ce --epochs 15 --out artifacts/resnet50_ce
python scripts.py train --metadata data/HAM10000_metadata.csv --images data/images --model efficientnet_b0 --loss ce --epochs 15 --out artifacts/efficientnet_ce

# 3 — controlled imbalance runs on SAME split (compare using validation)
python scripts.py train --metadata data/HAM10000_metadata.csv --images data/images --model efficientnet_b0 --loss weighted_ce --epochs 15 --out artifacts/efficientnet_weighted
python scripts.py train --metadata data/HAM10000_metadata.csv --images data/images --model efficientnet_b0 --loss focal --epochs 15 --out artifacts/efficientnet_focal

# 4 — validate each candidate, select by validation Macro-F1 and Balanced Accuracy
python scripts.py validate --metadata data/HAM10000_metadata.csv --images data/images --checkpoint artifacts/efficientnet_weighted/best.pt --out reports/selected_val

# 5 — freeze chosen model/threshold; run TEST ONCE only after selection is final
python scripts.py test --metadata data/HAM10000_metadata.csv --images data/images --checkpoint artifacts/efficientnet_weighted/best.pt --threshold-json reports/selected_val/mel_threshold.json --out reports/final_test

# 6 — build release and start app; path is absolute in manifest
python scripts.py release --checkpoint artifacts/efficientnet_weighted/best.pt --threshold-json reports/selected_val/mel_threshold.json --out artifacts/release.json
streamlit run app/streamlit_app.py
```

**Reminder:** The shown `efficientnet_weighted` model is a placeholder *example*, not a recommendation or proven winner; choose the real best run using validation. Threshold is MEL one-vs-rest research flag and **does not override seven-class argmax metrics**. If no threshold meets MEL precision floor, release is blocked until a documented decision is made.

### Data handling and split correctness
- Metadata must contain exactly 10,015 rows, valid label set, unique image IDs and all readable image files.
- The split uses `StratifiedGroupKFold` candidate pairs, each lesion always wholly belongs to a single partition. Approximate 70/15/15 is attempted; exact proportions aren't guaranteed. Infeasible full seven-class coverage causes an explicit error.
- Split selection uses only label distribution and group sizes, **not** model performance. Realized counts and SHA-256 are logged.
- The validation threshold is fit **only** with validation outputs; test command requires a previously exported threshold. Keep the locked test sealed until selection is finalized. Test result path blocks accidental reruns, but repository policy and reviewer discipline must also enforce one final run.

### Interpretation / limitations
- Outputs are research scores, not medical diagnoses. HAM10000 dermoscopic data is not representative of ordinary smartphone photos; softmax confidence doesn't certify OOD detection.
- No Fitzpatrick labels are available for skin-tone fairness audit. No claims of skin-tone coverage.
- Baseline/ResNet50/EfficientNet comparative evidence and MEL recall targets require actual experiment results; targets are aspirational.
- Avoid storing uploaded images, medical identities, predictions of real visitors, or sensitive details in logs.
- Default Grad-CAM is class-specific; heatmaps must be reviewed across correct/error samples, not treated as validation.

## Acceptance gates to finish Stage 5

1. `pytest -q` passes in a clean environment; 10,015 records verified and no corrupt/missing image.
2. Splits cover all seven classes in train/val/test and **zero `lesion_id` overlap**; manifest hash is tracked with run provenance.
3. Three checkpoints are independently loadable, with consistent split/seed, configs, histories and validation metrics.
4. CE, weighted CE, focal/augmentation controlled comparisons are recorded; actual chosen runs justified.
5. Locked test is **not run until after** final validation decision and threshold freeze.
6. Release manifest SHA validates; UI displays all 7 probability scores, visible pre-upload warning, qualitative Grad-CAM, invalid upload handling and no image persistence.

**Stage 6:** frozen grouped test completed, with bootstrap intervals, backend checks, final report and slides. Manual UI evidence (4 December 2026): launch, warnings, model loading, seven scores, prediction and Grad-CAM observed; PDF rejection shown; oversized/corrupt rejection user-confirmed. Local file-name comparison unchanged; external logs/temp storage not audited. Ten warm runs reportedly completed in about one second each; exact UI median/p95 not measured. Separate PNG and synthetic OOD runs remain undocumented. See ../Stage_6_Testing/UI_Acceptance_Checklist.csv.

## Practical GitHub integration checklist

1. Omar creates the main repository; everyone clones it, creates their assigned feature branch and opens a PR, rather than directly pushing to `main`.
2. Menna merges data contracts **first**: image paths, split CSV columns, split audit, metadata validation.
3. Ahmed and Arwa train independently on the **same exact split manifest** and record seeds, model configs, device, results and checkpoint hashes. Experiment outputs are shared privately via approved Drive storage, not GitHub binaries.
4. Fatma merges evaluation + Grad-CAM + Streamlit UI; Omar supplies one **validated and frozen** release manifest for the app.
5. Omar runs CI/pytest, checks imports/metadata/threshold conventions and approves merges. After the chosen validation winner is frozen, only Omar triggers the single locked test evaluation.
6. Stage 6 starts after the actual Stage 5 artifacts exist; it verifies model results, robustness, limitations, timing, report and the live demo.

**Important reproducibility note:** dependency ranges are specified here rather than fully pinned hashes. Before the final hand-in, export the actual environment (`python -m pip freeze > requirements-lock.txt`) and record the Git commit SHA and split SHA inside the experiment report. Actual model artifacts should be stored securely and released with their hashes; do not re-run the test set to select or tune models.


## Submission demo configuration
From this directory run `python -m streamlit run app/streamlit_app.py`. The checked-in `.streamlit/config.toml` sets the light theme and 10 MB upload limit. Keep all required model checkpoints in Git LFS. Do not rerun the held-out test to select a model.
