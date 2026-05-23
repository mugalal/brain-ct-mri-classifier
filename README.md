# Brain CT/MRI Classification System

A portfolio machine-learning project that classifies brain scan images into three classes:

- Hemorrhagic Stroke
- Ischemic Stroke
- Tumor

The project uses a ResNet18 image classifier built with PyTorch and serves predictions through a Gradio web interface. Grad-CAM visualizations are included to show which regions influenced the model prediction.

> Educational and research demo only. This project is not intended for clinical diagnosis or medical decision-making.

## Demo

![Training history](training_history.png)

![Confusion matrix](confusion_matrix.png)

![Grad-CAM visualizations](gradcam_visualizations.png)

## Features

- ResNet18 transfer-learning pipeline for 3-class brain scan classification
- Class-weighted loss to reduce the effect of dataset imbalance
- Stratified train/validation split
- Confusion matrix and classification report generation
- Grad-CAM explainability visualizations
- Gradio interface for local image upload and prediction

## Project Structure

```text
.
├── app.py                         # Gradio inference app
├── train.py                       # Training, evaluation, and Grad-CAM pipeline
├── best_brain_classifier.pth      # Trained model weights
├── confusion_matrix.png           # Evaluation artifact
├── gradcam_visualizations.png     # Explainability artifact
├── training_history.png           # Training curves
├── requirements.txt               # Python dependencies
└── Master_Dataset/                # Local dataset folder, ignored by Git
```

## Dataset

The local dataset snapshot contains 6,341 images:

| Class | Images |
| --- | ---: |
| Hemorrhagic | 1,094 |
| Ischemic | 1,130 |
| Tumor | 4,117 |

The raw image dataset is excluded from GitHub because of size and licensing/provenance concerns. To retrain the model, place an organized dataset in this structure:

```text
Master_Dataset/
├── Hemorrhagic/
├── Ischemic/
└── Tumor/
```

## Quickstart

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the local Gradio app:

```bash
python app.py
```

Open the local URL printed in the terminal, usually:

```text
http://127.0.0.1:7860
```

To create a temporary public Gradio link intentionally:

```bash
set GRADIO_SHARE=true
python app.py
```

## Training

Train from an already organized dataset:

```bash
python train.py --master Master_Dataset --epochs 20
```

Optionally organize raw source datasets first:

```bash
python train.py ^
  --organize ^
  --source-a "path\to\Brain_Stroke_CT_Dataset" ^
  --source-b "path\to\brain_tumor_mri\Training" ^
  --master Master_Dataset ^
  --epochs 20
```

Training writes:

- `best_brain_classifier.pth`
- `training_history.png`
- `confusion_matrix.png`
- `gradcam_visualizations.png`

## Model Summary

- Architecture: ResNet18
- Input size: 224 x 224 RGB
- Classes: Hemorrhagic Stroke, Ischemic Stroke, Tumor
- Reported validation accuracy: 99.4%
- Explainability: Grad-CAM over the final ResNet convolution block

## Important Limitations

- The model does not include a normal/no-disease class.
- The dataset mixes CT stroke images with MRI tumor images, so the model may learn modality or source-dataset differences instead of only pathology.
- Validation is image-level; medical ML projects should use patient-level splits and external validation.
- The reported accuracy should be treated as prototype performance, not clinical evidence.
- This app should not be used for diagnosis, triage, or treatment decisions.

## Portfolio Notes

This project demonstrates practical ML engineering skills: dataset preparation, transfer learning, class imbalance handling, model evaluation, visual explainability, and deployment through an interactive Python web app.
