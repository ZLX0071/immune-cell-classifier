r"""
Immune Cell Classifier

Streamlit app for classifying H&E immune-cell images as:
    B Cell, Macrophage, or T Cell.

Colab setup:
    !pip install streamlit grad-cam pyngrok -q
    from google.colab import drive
    drive.mount("/content/drive")

    !streamlit run /content/drive/My\ Drive/ImmuneCellClassifier/app.py
"""

from __future__ import annotations

import os
from threading import RLock

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

from image_input import MAX_MB, MAX_PIXELS, ImageInputError, decode_image

try:
    import matplotlib.pyplot as plt
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    GRADCAM_AVAILABLE = True
except (ImportError, OSError, RuntimeError):
    GRADCAM_AVAILABLE = False


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DRIVE_BASE = "/content/drive/My Drive/ImmuneCellClassifier"
DRIVE_CHECKPOINT_DIR = os.path.join(DRIVE_BASE, "checkpoints")

EFFICIENTNET_CKPT = os.path.join(DRIVE_CHECKPOINT_DIR, "efficientnet_best.pt")
DENSENET_CKPT     = os.path.join(DRIVE_CHECKPOINT_DIR, "densenet_best.pt")
MOBILENET_CKPT    = os.path.join(DRIVE_CHECKPOINT_DIR, "mobilenet_best.pt")
RESNET_CKPT       = os.path.join(DRIVE_CHECKPOINT_DIR, "resnet_best.pt")
VIT_CKPT          = os.path.join(DRIVE_CHECKPOINT_DIR, "vit_best.pt")

APP_DIR = Path(__file__).resolve().parent
LOCAL_CHECKPOINT_DIR = APP_DIR / "model_checkpoints"


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CLASS_NAMES  = ["B_Cells", "Macrophages", "T_Cells"]
CLASS_LABELS = ["B Cell", "Macrophage", "T Cell"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

INPUT_SIDE = 224
TRANSFORM = transforms.Compose([
    transforms.Resize((INPUT_SIDE, INPUT_SIDE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

BASE_MODEL_OPTIONS = [
    "EfficientNet-B0",
    "DenseNet121",
    "MobileNetV3-Large",
    "ResNet50",
    "ViT-B/16",
]

SUGGESTED_ENSEMBLE_OPTION = "Ensemble: (Default) MobileNetV3-Large + EfficientNet-B0 (suggested)"

ENSEMBLE_OPTIONS = {
    "Ensemble: EfficientNet-B0 + DenseNet121": ["EfficientNet-B0", "DenseNet121"],
    SUGGESTED_ENSEMBLE_OPTION: ["MobileNetV3-Large", "EfficientNet-B0"],
    "Ensemble: EfficientNet-B0 + ResNet50": ["EfficientNet-B0", "ResNet50"],
    "Ensemble: EfficientNet-B0 + ViT-B/16": ["EfficientNet-B0", "ViT-B/16"],
    "Ensemble: DenseNet121 + MobileNetV3-Large": ["DenseNet121", "MobileNetV3-Large"],
    "Ensemble: DenseNet121 + ResNet50": ["DenseNet121", "ResNet50"],
    "Ensemble: DenseNet121 + ViT-B/16": ["DenseNet121", "ViT-B/16"],
    "Ensemble: MobileNetV3-Large + ResNet50": ["MobileNetV3-Large", "ResNet50"],
    "Ensemble: MobileNetV3-Large + ViT-B/16": ["MobileNetV3-Large", "ViT-B/16"],
    "Ensemble: ResNet50 + ViT-B/16": ["ResNet50", "ViT-B/16"],
}

MODEL_OPTIONS = BASE_MODEL_OPTIONS + list(ENSEMBLE_OPTIONS.keys())

# Confidence threshold below which a low-confidence warning is shown
LOW_CONFIDENCE_THRESHOLD = 0.50


@dataclass(frozen=True)
class ModelSpec:
    display_name: str
    checkpoint_name: str
    drive_checkpoint: str
    builder: Callable[[], nn.Module]
    gradcam_target: Callable[[nn.Module], list[nn.Module]] | None
    reshape_transform: Callable[[torch.Tensor], torch.Tensor] | None = None


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------
class CellResNet50(nn.Module):
    """ResNet50 wrapper matching the saved resnet_best.pt checkpoint."""

    def __init__(self) -> None:
        super().__init__()
        base_model = models.resnet50(weights=None)
        self.features = nn.Sequential(
            base_model.conv1, base_model.bn1, base_model.relu,
            base_model.maxpool, base_model.layer1, base_model.layer2,
            base_model.layer3, base_model.layer4,
        )
        self.avgpool = base_model.avgpool
        self.classifier = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(2048, 256), nn.ReLU(),
            nn.BatchNorm1d(256), nn.Dropout(0.3), nn.Linear(256, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def build_efficientnet() -> nn.Module:
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_features, 3))
    return model


def build_densenet() -> nn.Module:
    model = models.densenet121(weights=None)
    model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1024, 3))
    return model


def build_mobilenet() -> nn.Module:
    model = models.mobilenet_v3_large(weights=None)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, 3)
    return model


def build_resnet() -> nn.Module:
    return CellResNet50()


def build_vit() -> nn.Module:
    model = models.vit_b_16(weights=None)
    model.heads.head = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.heads.head.in_features, 3),
    )
    return model


def vit_reshape_transform(tensor: torch.Tensor, height: int = 14, width: int = 14) -> torch.Tensor:
    tensor = tensor[:, 1:, :]
    tensor = tensor.reshape(tensor.size(0), height, width, tensor.size(2))
    return tensor.permute(0, 3, 1, 2)


MODEL_SPECS = {
    "EfficientNet-B0": ModelSpec(
        display_name="EfficientNet-B0",
        checkpoint_name="efficientnet_best.pt",
        drive_checkpoint=EFFICIENTNET_CKPT,
        builder=build_efficientnet,
        gradcam_target=lambda model: [model.features[-1]],
    ),
    "DenseNet121": ModelSpec(
        display_name="DenseNet121",
        checkpoint_name="densenet_best.pt",
        drive_checkpoint=DENSENET_CKPT,
        builder=build_densenet,
        gradcam_target=lambda model: [model.features[-1]],
    ),
    "MobileNetV3-Large": ModelSpec(
        display_name="MobileNetV3-Large",
        checkpoint_name="mobilenet_best.pt",
        drive_checkpoint=MOBILENET_CKPT,
        builder=build_mobilenet,
        gradcam_target=lambda model: [model.features[-1]],
    ),
    "ResNet50": ModelSpec(
        display_name="ResNet50",
        checkpoint_name="resnet_best.pt",
        drive_checkpoint=RESNET_CKPT,
        builder=build_resnet,
        gradcam_target=lambda model: [model.features[-1]],
    ),
    "ViT-B/16": ModelSpec(
        display_name="ViT-B/16",
        checkpoint_name="vit_best.pt",
        drive_checkpoint=VIT_CKPT,
        builder=build_vit,
        gradcam_target=lambda model: [model.encoder.layers[-1].ln_1],
        reshape_transform=vit_reshape_transform,
    ),
}

# ---------------------------------------------------------------------------
# Loading and inference
# ---------------------------------------------------------------------------
def resolve_checkpoint_path(spec: ModelSpec) -> Path:
    env_dir = os.environ.get("IMMUNE_CELL_CHECKPOINT_DIR")
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir) / spec.checkpoint_name)
    candidates.extend([
        Path(spec.drive_checkpoint),
        LOCAL_CHECKPOINT_DIR / spec.checkpoint_name,
        APP_DIR / spec.checkpoint_name,
    ])
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(spec.checkpoint_name)


def extract_state_dict(checkpoint: object) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return value
    return checkpoint


def load_model(model_key: str) -> nn.Module:
    spec = MODEL_SPECS[model_key]
    checkpoint_path = resolve_checkpoint_path(spec)
    stat = checkpoint_path.stat()
    return cached_model(model_key, checkpoint_path, stat.st_mtime_ns, stat.st_size)


@st.cache_resource(show_spinner=False, max_entries=5)
def cached_model(model_key: str, checkpoint_path: Path, modified: int, size: int) -> nn.Module:
    spec = MODEL_SPECS[model_key]
    model = spec.builder()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(extract_state_dict(checkpoint))
    model.to(DEVICE)
    model.eval()
    return model


def get_selected_model_keys(selection: str) -> list[str]:
    if selection in ENSEMBLE_OPTIONS:
        return ENSEMBLE_OPTIONS[selection]
    return [selection]


def predict(selection: str, tensor: torch.Tensor) -> tuple[int, np.ndarray, dict[str, np.ndarray]]:
    model_keys = get_selected_model_keys(selection)
    component_probs = {}
    with torch.no_grad():
        for key in model_keys:
            model = load_model(key)
            probs = F.softmax(model(tensor), dim=1).squeeze(0).cpu().numpy()
            if probs.shape != (len(CLASS_LABELS),) or not np.isfinite(probs).all():
                raise ValueError("Invalid model probabilities")
            component_probs[key] = probs
    avg_probs = np.mean(np.stack(list(component_probs.values()), axis=0), axis=0)
    pred_class = int(avg_probs.argmax())
    return pred_class, avg_probs, component_probs


# ---------------------------------------------------------------------------
# Grad-CAM
# ---------------------------------------------------------------------------
def build_gradcam(model_key: str, model: nn.Module) -> "GradCAM":
    spec = MODEL_SPECS[model_key]
    kwargs: dict = {
        "model": model,
        "target_layers": spec.gradcam_target(model),
    }
    if spec.reshape_transform is not None:
        kwargs["reshape_transform"] = spec.reshape_transform
    return GradCAM(**kwargs)


def make_gradcam_figure(
    image_array: np.ndarray,
    cam_map: np.ndarray,
    model_name: str,
) -> "plt.Figure":
    overlay = show_cam_on_image(image_array, cam_map, use_rgb=True)
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.4), layout="constrained")
    fig.suptitle(model_name, fontsize=12, fontweight="bold")

    axes[0].imshow(image_array)
    axes[0].set_title("Model input", fontsize=10)
    axes[0].axis("off")

    axes[1].imshow(overlay)
    axes[1].set_title("Grad-CAM", fontsize=10)
    axes[1].axis("off")

    scale = plt.cm.ScalarMappable(
        cmap="jet",
        norm=plt.Normalize(vmin=0, vmax=1),
    )
    scale.set_array([])
    colorbar = fig.colorbar(scale, ax=axes[1], fraction=0.046, pad=0.04)
    colorbar.set_label("Relative influence", rotation=270, labelpad=14)
    colorbar.set_ticks([0, 0.5, 1])
    colorbar.set_ticklabels(["Low", "Medium", "High"])


    return fig


def render_gradcam(
    selection: str,
    tensor: torch.Tensor,
    pil_img: Image.Image,
    pred_class: int,
) -> None:
    if not GRADCAM_AVAILABLE:
        st.info(
            "Grad-CAM is not installed. Run `pip install grad-cam` to enable heatmaps."
        )
        return

    st.subheader("Model explanation (Grad-CAM)")

    st.write(f"Target class · **{CLASS_LABELS[pred_class]}**")
    st.caption("Warm areas indicate stronger relative influence for this target. "
               "Each map has its own scale. Colors do not represent probabilities.")
    with st.expander("How to read these heatmaps"):
        st.write("Compare the resized input with the overlay. Check for responses to "
                 "background or staining artifacts. Maps cannot confirm cell identity. "
                 "Both ensemble members explain the same target even if their top scores differ.")

    image_array = np.asarray(TRANSFORM.transforms[0](pil_img), dtype=np.float32) / 255
    keys = get_selected_model_keys(selection)
    for column, key in zip(st.columns(len(keys)), keys):
        with column, st.spinner(f"Generating {key} heatmap…"):
            fig = model = activation = None
            try:
                model = load_model(key)
                with build_gradcam(key, model) as cam:
                    activation = cam(
                        input_tensor=tensor, targets=[ClassifierOutputTarget(pred_class)]
                    )[0]
                if activation is None or not np.isfinite(activation).all() or np.ptp(activation) == 0:
                    st.info(f"{key} produced no usable spatial contrast for this target.")
                    continue
                fig = make_gradcam_figure(image_array, activation, key)
                st.pyplot(fig)
            except Exception:
                st.warning(f"{key} heatmap unavailable. Check Grad-CAM compatibility and memory.")
            finally:
                if model is not None:
                    model.zero_grad(set_to_none=True)
                if fig is not None:
                    plt.close(fig)


@st.cache_resource
def inference_lock():
    # Cached models share Grad-CAM hooks across Streamlit sessions.
    return RLock()


def checkpoint_panel(selection, status_slot):
    missing = []
    rows = []
    for key, spec in MODEL_SPECS.items():
        try:
            resolve_checkpoint_path(spec)
            status = "Found"
        except OSError:
            status = "Missing or inaccessible"
            if key in get_selected_model_keys(selection):
                missing.append(key)
        rows.append({"Model": key, "File": spec.checkpoint_name, "Status": status})
    if missing:
        status_slot.warning(
            f"**Preview only** · Weights unavailable for {' and '.join(missing)}. "
            "See Checkpoint setup for file names."
        )
    else:
        status_slot.empty()
        st.caption("Selected files found · Contents checked during inference")
    with st.expander("Checkpoint setup"):
        st.write("Place trusted weights in `model_checkpoints/` or set "
                 "`IMMUNE_CELL_CHECKPOINT_DIR`. In Colab, mount Google Drive. "
                 "Refresh after adding files or select a model with available weights.")
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.button("Refresh status")
    return not missing


def show_prediction(selection, image):
    try:
        with st.spinner("Running inference…"):
            tensor = TRANSFORM(image).unsqueeze(0).to(DEVICE)
            index, scores, components = predict(selection, tensor)
    except FileNotFoundError:
        st.error("Checkpoint missing. Refresh status and check the selected model files.")
        return
    except Exception:
        st.error("Prediction unavailable. Check that the weights match the selected "
                 "architecture and that the device has enough memory. No result was produced.")
        return

    st.subheader(f"{CLASS_LABELS[index]} · {scores[index]:.1%}")
    if scores[index] < LOW_CONFIDENCE_THRESHOLD:
        st.warning("**Low confidence** · Top score below 50%. Request manual review by a pathologist.")
    st.caption("Uncalibrated model probabilities. Even a high score requires independent review.")
    for label, score in zip(CLASS_LABELS, scores):
        st.progress(float(score), text=f"{label} · {score:.1%}")
    with st.expander("Probability values and model comparison"):
        table = {"Combined": scores, **components} if len(components) > 1 else components
        st.dataframe(pd.DataFrame(table, index=CLASS_LABELS).round(4))
    return tensor, index


def clear_sample():
    # Streamlit does not allow assigning a file uploader value via session_state.
    st.session_state.upload_version += 1


def render_sample(file):
    st.button("Clear sample", on_click=clear_sample)
    try:
        if file.size > MAX_MB * 1024**2:
            raise ImageInputError(f"Choose a file no larger than {MAX_MB} MB.")
        image = decode_image(file.getvalue())
    except ImageInputError as error:
        st.error(str(error))
        return None

    feedback = st.empty()
    preview = image.copy()
    preview.thumbnail((380, 380))
    st.image(preview, caption=f"{image.width} × {image.height} px · RGB")
    if all(low == high for low, high in image.getextrema()):
        feedback.warning(
            "This image is a single solid color. Prediction skipped. "
            "Check the crop and upload a different image."
        )
        return None

    notes = [f"Model input · {INPUT_SIDE} × {INPUT_SIDE} px."]
    if image.width != image.height:
        notes.append("Resizing to a square changes proportions. Check the crop.")
    if min(image.size) < INPUT_SIDE:
        notes.append("Upscaling cannot recover missing detail.")
    feedback.caption(" ".join(notes))
    return image


def main():
    st.set_page_config(page_title="Immune Cell Classifier", page_icon="🔬", layout="wide")
    st.markdown((APP_DIR / "header.html").read_text(), unsafe_allow_html=True)
    status_slot = st.empty()
    upload, settings = st.columns([1.15, 1], gap="large")
    with upload:
        st.subheader("Cell image")
        st.caption(f"One de-identified PNG or JPEG · Up to {MAX_MB} MB and {MAX_PIXELS:,} pixels")
        st.session_state.setdefault("upload_version", 0)
        file = st.file_uploader(
            "Upload a cell image", type=["png", "jpg", "jpeg"],
            key=f"crop_{st.session_state.upload_version}", label_visibility="collapsed",
        )
        preview_slot = st.empty()
    with settings:
        st.subheader("Model")
        selection = st.selectbox(
            "Model", MODEL_OPTIONS, index=MODEL_OPTIONS.index(SUGGESTED_ENSEMBLE_OPTION),
            format_func=lambda option: " + ".join(get_selected_model_keys(option)),
            label_visibility="collapsed",
        )
        if selection == SUGGESTED_ENSEMBLE_OPTION:
            st.caption("Default ensemble · Equal weight for both models")
        explain = st.checkbox("Show Grad-CAM heatmaps", value=True)
        ready = checkpoint_panel(selection, status_slot)
        prediction_slot = st.empty()
    explanation_slot = st.empty()

    # Remove previous outputs before decoding the replacement or waiting on the model.
    if file is not None:
        with preview_slot.container():
            image = render_sample(file)
        if image is not None and ready:
            with inference_lock():
                with prediction_slot.container():
                    result = show_prediction(selection, image)
                if result and explain:
                    with explanation_slot.container():
                        st.divider()
                        render_gradcam(selection, result[0], image, result[1])

    st.divider()
    with st.expander("Model performance and study context"):
        st.markdown(
            """
            | Model | Accuracy | Macro F1 | ROC-AUC |
            |---|---|---|---|
            | ResNet50 | 0.604 | 0.451 | 0.657 |
            | DenseNet121 | 0.545 | 0.448 | 0.689 |
            | EfficientNet-B0 | 0.606 | 0.453 | 0.707 |
            | ViT-B/16 | 0.574 | 0.449 | 0.690 |
            | MobileNetV3 | 0.621 | 0.455 | 0.644 |
            | **MobileNetV3 + EfficientNet-B0 (default ensemble)** | **0.612** | **0.488** | — |
            """
        )

        st.divider()
        st.header("Project context")
        st.markdown(
            """
            **Task:** 3-class H&E immune-cell classification

            **Classes:** B Cell, Macrophage, T Cell

            **Training:** pretrained CNN/transformer backbones, two-phase
            fine-tuning, weighted sampling for class imbalance.

            **Final ensemble:** MobileNetV3-Large + EfficientNet-B0 soft voting,
            chosen for strong validation performance and complementary errors
            (error correlation 0.388).
            """
        )
        st.caption(f"Running on: {DEVICE}")


if __name__ == "__main__":
    main()
