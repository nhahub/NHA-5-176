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
- Stage 6 — Final locked test, verification and reporting (pending)

## Stage 5 validation results

| Experiment | Accuracy | Macro-F1 | Balanced accuracy |
|---|---:|---:|---:|
| EfficientNet-B0 CE (selected) | 83.79% | 73.07% | 72.40% |
| EfficientNet weighted CE | 82.25% | 72.75% | 75.59% |
| ResNet50 CE retry | 83.79% | 72.05% | 71.06% |
| EfficientNet no augmentation | 83.09% | 71.61% | 70.39% |
| EfficientNet focal | 40.08% | 39.29% | 69.21% |
| Baseline CNN | 73.00% | 36.48% | 32.86% |

These are recorded validation results, not test results. Selected MEL threshold 0.136721; recall 66.89%, precision 40.91%. The recall target of 80% at precision ≥40% was not met. The macro-F1 test target of 0.70 cannot be confirmed from validation alone. The 1,452-image test set remains reserved for Stage 6. UI verification is pending in the supplied summary.

![Validation comparison](Stage_5_Implementation/reports/model_comparison.png)

## Run the research demo
```bash
cd Stage_5_Implementation
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```
The selected checkpoint and portable release manifest are included. Use only public dermoscopy research samples; do not upload personal medical images. See Stage 5 README for Colab, training and test protocol.

## Team
| Member | Responsibility |
|---|---|
| Omar Ayman | Team lead, training pipeline, integration and reporting |
| Menna Hesham | Dataset, EDA, grouped splits and dataloaders |
| Ahmed Khaled | Baseline CNN, ResNet50 and experiments |
| Arwa Mohamed | EfficientNet-B0, imbalance and threshold analysis |
| Fatma Mahmoud | Evaluation, Grad-CAM and Streamlit |

## Limitations and references
HAM10000 lacks Fitzpatrick skin-type labels; subgroup fairness is not established. Confidence is not a validated OOD detector. Raw dataset images and nonselected model weight binaries are not included; comply with dataset licensing.

- Tschandl et al. (2018), HAM10000: https://doi.org/10.1038/sdata.2018.161
- Codella et al. (2019), ISIC 2018: https://arxiv.org/abs/1902.03368
