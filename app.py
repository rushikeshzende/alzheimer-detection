import os
import io
import tempfile
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
from torchvision import models, transforms

import numpy as np
from PIL import Image

import streamlit as st

from gradcam_pp import GradCAMPlusPlus
from pdf_generator import generate_pdf

# ----------------------------
# CONFIG & CONSTANTS
# ----------------------------
CLASS_NAMES = ["MildDemented", "ModerateDemented", "NonDemented", "VeryMildDemented"]
DEVICE = torch.device("cpu")

st.set_page_config(
    page_title="Alzheimer MRI Diagnostic",
    page_icon="🧠",
    layout="wide",
)


# ----------------------------
# GLOBAL STYLES (HEALTHCARE THEME)
# ----------------------------
def inject_css():
    st.markdown(
        """
        <style>
        /* Global layout */
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
            max-width: 1200px;
        }
        body {
            background: #f5f7fb;
        }

        /* Hero header */
        .hero {
            padding: 1.2rem 1.5rem;
            border-radius: 14px;
            background: linear-gradient(135deg, #0f172a 0%, #1f2937 60%, #0f766e 100%);
            color: white;
            box-shadow: 0 12px 28px rgba(15, 23, 42, 0.45);
            margin-bottom: 1.2rem;
        }
        .hero-title {
            font-size: 1.4rem;
            font-weight: 700;
            letter-spacing: 0.02em;
        }
        .hero-subtitle {
            font-size: 0.9rem;
            opacity: 0.85;
        }
        .hero-pill {
            display: inline-flex;
            align-items: center;
            padding: 0.2rem 0.7rem;
            border-radius: 999px;
            background: rgba(15, 118, 110, 0.16);
            font-size: 0.75rem;
            margin-top: 0.4rem;
        }

        /* Utility: card */
        .card {
            border-radius: 14px;
            background: #ffffff;
            padding: 1rem 1.2rem;
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.08);
            border: 1px solid #e5e7eb;
        }
        .card-soft {
            border-radius: 14px;
            background: #f9fafb;
            padding: 0.9rem 1.1rem;
            border: 1px dashed #d1d5db;
        }
        .card-title {
            font-size: 0.95rem;
            font-weight: 600;
            color: #0f172a;
            margin-bottom: 0.4rem;
        }
        .card-subtitle {
            font-size: 0.8rem;
            color: #6b7280;
            margin-bottom: 0.6rem;
        }

        /* Badges */
        .badge-pill {
            display: inline-flex;
            align-items: center;
            padding: 0.15rem 0.7rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 500;
        }
        .badge-accent {
            background: rgba(37, 99, 235, 0.09);
            color: #1d4ed8;
        }
        .badge-success {
            background: rgba(22, 163, 74, 0.08);
            color: #15803d;
        }
        .badge-warn {
            background: rgba(234, 179, 8, 0.12);
            color: #92400e;
        }

        /* CTA Button style */
        .stButton>button {
            border-radius: 999px;
            border: none;
            background: linear-gradient(135deg, #1d4ed8, #0f766e);
            color: #fff;
            font-weight: 600;
            padding: 0.45rem 1.3rem;
            box-shadow: 0 10px 20px rgba(37, 99, 235, 0.35);
        }
        .stButton>button:hover {
            filter: brightness(1.05);
            box-shadow: 0 12px 26px rgba(15, 23, 42, 0.45);
        }

        /* Alerts */
        .alert {
            border-radius: 12px;
            padding: 0.6rem 0.8rem;
            font-size: 0.8rem;
            margin-bottom: 0.5rem;
        }
        .alert-info {
            background: #eff6ff;
            border: 1px solid #bfdbfe;
            color: #1d4ed8;
        }
        .alert-error {
            background: #fef2f2;
            border: 1px solid #fecaca;
            color: #b91c1c;
        }

        /* Prediction number */
        .prediction-pill {
            padding: 0.25rem 0.8rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            background: rgba(15, 23, 42, 0.04);
            color: #111827;
            display: inline-flex;
            align-items: center;
            gap: 0.3rem;
        }
        .confidence {
            font-size: 1.7rem;
            font-weight: 700;
            color: #0f766e;
        }
        .confidence-label {
            font-size: 0.8rem;
            color: #6b7280;
        }

        /* Image frame */
        .image-frame {
            border-radius: 14px;
            background: #020617;
            padding: 0.4rem;
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.6);
        }
        .image-caption {
            font-size: 0.78rem;
            color: #9ca3af;
            margin-top: 0.2rem;
            text-align: center;
        }

        /* Tabs override a bit for compactness */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.15rem;
        }
        .stTabs [data-baseweb="tab"] {
            padding: 0.35rem 0.8rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_css()


# ----------------------------
# MODEL / PIPELINE
# ----------------------------
@st.cache_resource(show_spinner=False)
def load_model():
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))

    # Flexible model path resolution
    candidate_paths = [
        Path("best_model.pth"),
        Path("best_resnet18_alzheimer.pth"),
        Path("models/best_resnet18_alzheimer.pth"),
    ]

    model_path = None
    for p in candidate_paths:
        if p.exists():
            model_path = p
            break

    if model_path is None:
        raise FileNotFoundError(
            "Could not find model weights. Expected one of:\n"
            " - best_model.pth\n"
            " - best_resnet18_alzheimer.pth\n"
            " - models/best_resnet18_alzheimer.pth\n"
            "Place the .pth file in the app folder or update load_model()."
        )

    state_dict = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.eval()
    model.to(DEVICE)
    return model


def get_transforms():
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def preprocess_image(uploaded_file):
    image = Image.open(uploaded_file).convert("RGB")
    tfm = get_transforms()
    tensor = tfm(image).unsqueeze(0)
    tmp_dir = tempfile.mkdtemp()
    img_path = os.path.join(tmp_dir, "input_mri.png")
    image.save(img_path)
    return tensor.to(DEVICE), img_path


def generate_gradcam_heatmap(model, input_tensor, orig_image_path):
    """
    Uses GradCAM++ on the last conv block and saves overlay image.
    """
    target_layer = model.layer4[-1]
    cam = GradCAMPlusPlus(model=model, target_layer=target_layer)

    grayscale_cam = cam(input_tensor=input_tensor, target_category=None)
    grayscale_cam = grayscale_cam[0, :]  # (H, W)

    # load orig image for overlay
    orig = Image.open(orig_image_path).convert("RGB").resize((224, 224))
    orig_np = np.array(orig).astype(np.float32) / 255.0

    # normalize heatmap
    heatmap = (grayscale_cam - grayscale_cam.min()) / (
        grayscale_cam.max() - grayscale_cam.min() + 1e-8
    )
    heatmap = np.uint8(255 * heatmap)
    heatmap_color = np.stack([heatmap, np.zeros_like(heatmap), 255 - heatmap], axis=-1)

    heatmap_color = Image.fromarray(heatmap_color).resize((224, 224))
    heat_np = np.array(heatmap_color).astype(np.float32) / 255.0

    overlay = 0.55 * heat_np + 0.45 * orig_np
    overlay = np.clip(overlay, 0, 1)
    overlay_img = Image.fromarray((overlay * 255).astype(np.uint8))

    tmp_dir = Path(orig_image_path).parent
    gradcam_path = tmp_dir / "gradcam_pp_overlay.png"
    overlay_img.save(gradcam_path)

    return str(gradcam_path)


def predict(model, input_tensor):
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        idx = int(np.argmax(probs))
        return CLASS_NAMES[idx], float(probs[idx])


# ----------------------------
# MAIN APP
# ----------------------------
def main():
    # Hero header
    st.markdown(
        """
        <div class="hero">
          <div class="hero-title">Alzheimer MRI Diagnostic</div>
          <div class="hero-subtitle">
            Upload a brain MRI scan, view the Grad-CAM++ explanation, and export a clinician-ready report.
          </div>
          <div class="hero-pill">
            🧠 Grad-CAM++ • 4-Class ResNet-18 • On-device Inference
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 👉 Updated to use silver ratio (center ≈ 1.414 × side)
    col_left, col_center, col_right = st.columns([1, 1.414, 1])

    model = load_model()

    # Session state for results
    if "prediction" not in st.session_state:
        st.session_state.prediction = None
        st.session_state.confidence = None
        st.session_state.input_path = None
        st.session_state.gradcam_path = None
        st.session_state.pdf_bytes = None

    # -------- LEFT: INPUT --------
    with col_left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown(
            '<div class="card-title">Scan Input</div>'
            '<div class="card-subtitle">Upload an MRI brain slice (PNG/JPG).</div>',
            unsafe_allow_html=True,
        )

        uploaded = st.file_uploader(
            "Upload MRI Scan", type=["png", "jpg", "jpeg"], label_visibility="collapsed"
        )

        st.markdown(
            """
            <div class="alert alert-info">
                ⚠️ Use de-identified scans only. This demo is for research/academic use.
            </div>
            """,
            unsafe_allow_html=True,
        )

        run_button = st.button("Run Analysis")

        st.markdown("</div>", unsafe_allow_html=True)

    # -------- PROCESSING LOGIC --------
    if run_button:
        if uploaded is None:
            st.sidebar.error("Please upload an MRI scan first.")
        else:
            with st.spinner("Running model inference and generating Grad-CAM++..."):
                tensor, input_path = preprocess_image(uploaded)
                pred, conf = predict(model, tensor)
                gradcam_path = generate_gradcam_heatmap(model, tensor, input_path)

                st.session_state.prediction = pred
                st.session_state.confidence = conf
                st.session_state.input_path = input_path
                st.session_state.gradcam_path = gradcam_path
                st.session_state.pdf_bytes = None  # reset PDF cache

    # -------- CENTER: IMAGE VIEWER --------
    with col_center:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown(
            '<div class="card-title">Imaging Viewer</div>'
            '<div class="card-subtitle">Switch between raw MRI and Grad-CAM++ overlay.</div>',
            unsafe_allow_html=True,
        )

        if st.session_state.input_path is None:
            st.markdown(
                """
                <div class="card-soft">
                    <div style="font-size:0.85rem; color:#6b7280;">
                        No scan loaded yet. Upload an MRI on the left and click <b>Run Analysis</b>.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            tabs = st.tabs(["MRI Scan", "Grad-CAM++ Heatmap", "Side-by-Side"])

            with tabs[0]:
                st.markdown('<div class="image-frame">', unsafe_allow_html=True)
                st.image(st.session_state.input_path, use_column_width=True)
                st.markdown("</div>", unsafe_allow_html=True)
                st.markdown(
                    '<div class="image-caption">Input brain MRI (preprocessed to 224×224 for the model).</div>',
                    unsafe_allow_html=True,
                )

            with tabs[1]:
                st.markdown('<div class="image-frame">', unsafe_allow_html=True)
                st.image(st.session_state.gradcam_path, use_column_width=True)
                st.markdown("</div>", unsafe_allow_html=True)
                st.markdown(
                    '<div class="image-caption">Grad-CAM++ overlay highlighting model focus regions.</div>',
                    unsafe_allow_html=True,
                )

            with tabs[2]:
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown('<div class="image-frame">', unsafe_allow_html=True)
                    st.image(st.session_state.input_path, use_column_width=True)
                    st.markdown("</div>", unsafe_allow_html=True)
                    st.markdown(
                        '<div class="image-caption">Original MRI</div>',
                        unsafe_allow_html=True,
                    )
                with col2:
                    st.markdown('<div class="image-frame">', unsafe_allow_html=True)
                    st.image(st.session_state.gradcam_path, use_column_width=True)
                    st.markdown("</div>", unsafe_allow_html=True)
                    st.markdown(
                        '<div class="image-caption">Grad-CAM++ Focus Map</div>',
                        unsafe_allow_html=True,
                    )

        st.markdown("</div>", unsafe_allow_html=True)

    # -------- RIGHT: PREDICTION + PDF --------
    with col_right:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown(
            '<div class="card-title">Prediction Summary</div>'
            '<div class="card-subtitle">Model output and report export.</div>',
            unsafe_allow_html=True,
        )

        if st.session_state.prediction is None:
            st.markdown(
                """
                <div class="alert alert-info">
                    No prediction yet. Once you run analysis, the model output will appear here.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            pred = st.session_state.prediction
            conf = st.session_state.confidence

            st.markdown(
                f"""
                <div class="prediction-pill">
                    <span>Stage:</span> <span style="color:#0f172a;">{pred}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("<br/>", unsafe_allow_html=True)

            st.markdown(
                f"""
                <div class="confidence">{conf * 100:.2f}%</div>
                <div class="confidence-label">Model confidence</div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("<br/>", unsafe_allow_html=True)

            st.markdown(
                f"""
                <div style="font-size:0.86rem; color:#374151; margin-bottom:0.6rem;">
                    Based on the provided MRI slice, the system <b>leans towards</b> the
                    stage: <b>{pred}</b>. This is an AI assistance output and must be
                    interpreted by a qualified clinician.
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("---")

            pdf_button = st.button("Generate PDF Report")

            if pdf_button:
                if (
                    st.session_state.input_path is not None
                    and st.session_state.gradcam_path is not None
                ):
                    with st.spinner("Building premium Grad-CAM++ PDF report..."):
                        tmp_pdf_dir = tempfile.mkdtemp()
                        pdf_path = os.path.join(tmp_pdf_dir, "diagnosis_report.pdf")

                        generate_pdf(
                            image_path=st.session_state.input_path,
                            gradcam_path=st.session_state.gradcam_path,
                            prediction=st.session_state.prediction,
                            confidence=st.session_state.confidence,
                            output_path=pdf_path,
                        )

                        with open(pdf_path, "rb") as f:
                            st.session_state.pdf_bytes = f.read()
                else:
                    st.error("Missing image paths for PDF generation.")

            if st.session_state.pdf_bytes is not None:
                st.download_button(
                    label="⬇️ Download PDF",
                    data=st.session_state.pdf_bytes,
                    file_name=f"alzheimers_mri_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                    mime="application/pdf",
                )
            else:
                st.markdown(
                    """
                    <div style="font-size:0.8rem; color:#6b7280;">
                        Generate a report to enable PDF download.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
