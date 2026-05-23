from pathlib import Path
import os

import cv2
import gradio as gr
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_brain_classifier.pth"
CLASS_NAMES = ["Hemorrhagic Stroke", "Ischemic Stroke", "Tumor"]
CLASS_COLORS = {
    "Hemorrhagic Stroke": "#d92d20",
    "Ischemic Stroke": "#2563eb",
    "Tumor": "#ea580c",
}


class BrainClassifier(nn.Module):
    """ResNet18 classifier head for three brain-scan classes."""

    def __init__(self, num_classes=3):
        super().__init__()
        self.resnet = models.resnet18(weights=None)
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(num_features, num_classes)

    def forward(self, x):
        return self.resnet(x)


class GradCAM:
    """Generate Grad-CAM heatmaps from the final ResNet convolution block."""

    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, inputs, output):
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, image, class_idx):
        self.model.eval()
        output = self.model(image)
        self.model.zero_grad()
        output[0, class_idx].backward()

        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        cam = torch.relu(cam).squeeze().cpu().numpy()
        return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model weights not found at {MODEL_PATH}. "
            "Place best_brain_classifier.pth in the project root before running the app."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BrainClassifier(num_classes=len(CLASS_NAMES))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model = model.to(device)
    model.eval()
    return model, device


model, device = load_model()
gradcam = GradCAM(model, model.resnet.layer4[-1].conv2)

transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def predict_image(image):
    """Return prediction HTML, Grad-CAM heatmap, and overlay visualization."""
    if image is None:
        return None, None, None

    pil_image = Image.fromarray(image).convert("RGB")
    input_tensor = transform(pil_image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    predicted_class = predicted.item()
    confidence_score = confidence.item()
    probs = probabilities[0].cpu().numpy()

    cam = gradcam.generate(input_tensor, predicted_class)
    img_resized = cv2.resize(image, (224, 224))
    cam_resized = cv2.resize(cam, (224, 224))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(img_resized, 0.6, heatmap, 0.4, 0)

    result_class = CLASS_NAMES[predicted_class]
    result_color = CLASS_COLORS[result_class]
    rows = "".join(
        f"<p><span style='color:{CLASS_COLORS[name]}'>●</span> "
        f"{name}: <strong>{probs[i] * 100:.1f}%</strong></p>"
        for i, name in enumerate(CLASS_NAMES)
    )

    result_html = f"""
    <div class="result-card">
        <p class="eyebrow">Predicted class</p>
        <h2 style="color: {result_color};">{result_class}</h2>
        <p class="confidence">Confidence: <strong>{confidence_score * 100:.1f}%</strong></p>
        <div class="probabilities">{rows}</div>
        <p class="disclaimer">Research demo only. Not for clinical diagnosis.</p>
    </div>
    """

    return result_html, heatmap, overlay


CUSTOM_CSS = """
.gradio-container {
    font-family: Inter, Arial, sans-serif;
    max-width: 1180px !important;
}
.hero {
    background: linear-gradient(135deg, #172554 0%, #0f766e 100%);
    border-radius: 14px;
    color: white;
    padding: 28px 32px;
    margin-bottom: 22px;
}
.hero h1 {
    font-size: 34px;
    margin: 0 0 8px;
}
.hero p {
    font-size: 16px;
    line-height: 1.55;
    margin: 0;
    opacity: 0.94;
}
.panel {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 16px;
}
.result-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 22px;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
}
.result-card h2 {
    font-size: 32px;
    margin: 4px 0 10px;
}
.eyebrow {
    color: #64748b;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.08em;
    margin: 0;
    text-transform: uppercase;
}
.confidence {
    color: #334155;
    font-size: 18px;
}
.probabilities {
    background: #f8fafc;
    border-radius: 8px;
    margin-top: 16px;
    padding: 10px 14px;
}
.probabilities p {
    margin: 6px 0;
}
.disclaimer, .footer {
    color: #64748b;
    font-size: 13px;
}
"""


with gr.Blocks(title="Brain CT/MRI Classifier") as demo:
    gr.HTML(
        """
        <section class="hero">
            <h1>Brain CT/MRI Classification System</h1>
            <p>
                A PyTorch and Gradio portfolio project for classifying brain scans into
                hemorrhagic stroke, ischemic stroke, and tumor classes, with Grad-CAM
                visual explanations for model focus regions.
            </p>
        </section>
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Upload scan")
            input_image = gr.Image(label="Brain CT or MRI image", type="numpy")
            predict_btn = gr.Button("Analyze scan", variant="primary", size="lg")
            gr.HTML(
                """
                <div class="panel">
                    <strong>Supported labels</strong>
                    <p>Hemorrhagic Stroke, Ischemic Stroke, Tumor</p>
                    <p class="disclaimer">
                        The model does not include a normal/no-disease class and should not
                        be used for medical decisions.
                    </p>
                </div>
                """
            )

        with gr.Column(scale=2):
            gr.Markdown("### Analysis results")
            result_output = gr.HTML(label="Prediction")
            with gr.Row():
                gradcam_output = gr.Image(label="Grad-CAM heatmap", type="numpy")
                overlay_output = gr.Image(label="Overlay visualization", type="numpy")

    gr.HTML(
        """
        <p class="footer">
            Model: ResNet18 + Grad-CAM | Reported validation accuracy: 99.4% |
            Dataset snapshot: 6,341 CT/MRI scans. Educational use only.
        </p>
        """
    )

    predict_btn.click(
        fn=predict_image,
        inputs=input_image,
        outputs=[result_output, gradcam_output, overlay_output],
    )


if __name__ == "__main__":
    share = os.getenv("GRADIO_SHARE", "false").lower() == "true"
    server_name = os.getenv("GRADIO_SERVER_NAME", "127.0.0.1")
    server_port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))

    print("=" * 70)
    print("Launching Brain CT/MRI Classification Web Interface")
    print("=" * 70)
    print(f"Device: {device.upper()}")
    print(f"Model: ResNet18 ({len(CLASS_NAMES)} classes)")
    print(f"Classes: {', '.join(CLASS_NAMES)}")
    print(f"Share public link: {share}")
    print("=" * 70)

    demo.launch(
        css=CUSTOM_CSS,
        share=share,
        server_name=server_name,
        server_port=server_port,
        show_error=True,
    )
