# Model Card: Brain CT/MRI Classifier

## Intended Use

This model is a portfolio and educational demo for classifying brain scan images into hemorrhagic stroke, ischemic stroke, and tumor categories.

It is not intended for clinical diagnosis, triage, treatment planning, or any medical decision-making.

## Model Details

- Base architecture: ResNet18
- Framework: PyTorch
- Input: 224 x 224 RGB image
- Output classes: Hemorrhagic Stroke, Ischemic Stroke, Tumor
- Explainability method: Grad-CAM

## Dataset Snapshot

The local dataset used for this version contains 6,341 images:

| Class | Images |
| --- | ---: |
| Hemorrhagic | 1,094 |
| Ischemic | 1,130 |
| Tumor | 4,117 |

## Evaluation

The Gradio demo reports 99.4% validation accuracy from the project training run. This number should be interpreted cautiously because validation is image-level and the dataset combines different scan modalities and sources.

## Limitations

- No normal/no-disease class is included.
- The model may learn dataset-source or modality differences.
- No external validation dataset is included.
- No patient-level split is documented.
- The model has not been reviewed or validated for medical use.

## Ethical Considerations

Medical AI systems can cause harm if deployed without strong validation, clinical review, monitoring, and clear user safeguards. This repository presents the work as an ML engineering demo only.
