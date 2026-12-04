# DermaVision
### Deep Learning-Based Skin Lesion Classification Using HAM10000

**DEPI — AI & Data Science | Research and educational prototype.** Not a medical device; predictions and Grad-CAM are not medical advice or a diagnosis. Ordinary smartphone photos are outside the validated input domain.

## Project overview
Seven-class dermoscopic image classification using 10,015 HAM10000 images: akiec, bcc, bkl, df, mel, nv and vasc. Compare baseline CNN, ResNet50 and EfficientNet-B0; prevent lesion-level leakage; evaluate class imbalance, balanced accuracy, macro-F1 and melanoma recall/precision.

## Documentation
- [Stage 1 — Project Planning](DermaVision_S1_ProjectPlan_v2_REVISED.docx)
- [Stage 2 — Literature Review](DermaVision_S2_LiteratureReview_v2_REVISED.docx)
- [Stage 3 — Requirements](DermaVision_S3_Requirements_v2_REVISED.docx)
- [Stage 4 — System Analysis & Design](DermaVision_S4_System_Analysis_Design_v2.docx)
- [Stages 1–3 presentation](ML_Graduation_Project_Stages_1_to_3.pptx)
- [Stage 5 — Implementation](Stage_5_Implementation/README.md)
- [46-step Colab notebook](Stage_5_Implementation/notebooks/DermaVision_Stage5_Complete.ipynb)
- [Infographic](docs/DermaVision_AI_Roadmap_Infographic.png)
- [Project poster](docs/DermaVision_AI_Dermatology_Project_Poster.png)
- [Stage 6 — Testing notebook and instructions](Stage_6_Testing/README.md) (locked test completed; manual UI evidence recorded)

## Stage 5 validation results

| Experiment | Accuracy | Macro-F1 | Balanced accuracy |
|---|---:|---:|---:|
| EfficientNet-B0 CE (selected) | 83.79% | 73.07% | 72.40% |
| EfficientNet weighted CE | 82.25% | 72.75% | 75.59% |
| ResNet50 CE retry | 83.79% | 72.05% | 71.06% |
| EfficientNet no augmentation | 83.09% | 71.61% | 70.39% |
| EfficientNet focal | 40.08% | 39.29% | 69.21% |
| Baseline CNN | 73.00% | 36.48% | 32.86% |

These are recorded validation results, not test results. Selected MEL threshold 0.136721; recall 66.89%, precision 40.91%. The recall target of 80% at precision ≥40% was not met. The frozen held-out test was completed in Stage 6; results below.

![Validation comparison](Stage_5_Implementation/reports/model_comparison.png)

## Stage 6 — Final held-out evaluation (4 December 2026)

| Metric | Validation | Test |
|---|---:|---:|
| Accuracy | 83.79% | 84.30% |
| Macro-F1 | 73.07% | 70.91% |
| Balanced accuracy | 72.40% | 71.80% |
| MEL alert recall | 66.89% | 77.22% |
| MEL alert precision | 40.91% | 54.94% |

- 1,452 test images; 1,067 test lesions; no lesion overlap across partitions.
- Frozen checkpoint, split and threshold hashes match the Stage 5 archive.
- Macro-F1 ≥ 0.70: **met**. MEL alert recall ≥ 0.80 at precision ≥ 0.40: **not met**.
- 5/5 unit tests and 10/10 backend functional tests passed. CPU warm backend median 45.96 ms; p95 55.68 ms (10 runs, excludes UI and Grad-CAM).
- Manual UI evidence (4 December 2026): launch, warnings, model loading, seven scores, prediction and Grad-CAM observed; PDF rejection shown; oversized/corrupt rejection user-confirmed. Local file-name comparison unchanged; external logs/temp storage not audited. Ten warm runs reportedly completed in about one second each; exact UI median/p95 not measured. Separate PNG and synthetic OOD runs remain undocumented. No test-based retuning.
- [Final report](DermaVision_Final_Project_Report.docx) · [Stage 6 report](Stage_6_Testing/DermaVision_Stage6_Final_Report.docx) · [Presentation](DermaVision_Final_Presentation.pptx) · [Evidence](Stage_6_Testing/reports/) · [UI checklist](Stage_6_Testing/UI_Acceptance_Checklist.csv)

![Held-out confusion matrix](Stage_6_Testing/reports/test_confusion_matrix.png)

## Run the research demo
```bash
cd Stage_5_Implementation
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```
The selected checkpoint and portable release manifest are required. The checked-in `.streamlit/config.toml` sets the light theme and 10 MB upload limit when launched from Stage_5_Implementation. Use only public dermoscopy research samples; do not upload personal medical images. See Stage 5 README for Colab, training and test protocol.

## Team
| Member | Responsibility |
|---|---|
| Omar Ayman | Team lead, training pipeline, integration and reporting |
| Menna Hesham | Dataset, EDA, grouped splits and dataloaders |
| Ahmed Khaled | Baseline CNN, ResNet50 and experiments |
| Arwa Mohamed | EfficientNet-B0, imbalance and threshold analysis |
| Fatma Mahmoud | Evaluation, Grad-CAM and Streamlit |

## Limitations and references
HAM10000 lacks Fitzpatrick skin-type labels; subgroup fairness is not established. Confidence is not a validated OOD detector. The submission is intended to retain all available Stage 5 trained checkpoints and validation evidence copied from the original Drive folder. Confirm checkpoint presence and Git LFS upload before submission. Raw HAM10000 image binaries are not supplied in the recovered archive; acquire them separately subject to dataset licensing.

- Tschandl et al. (2018), HAM10000: https://doi.org/10.1038/sdata.2018.161
- Codella et al. (2019), ISIC 2018: https://arxiv.org/abs/1902.03368
