"""
Farmer dashboard for banana leaf disease detection.

    streamlit run dashboard.py

Upload or photograph a banana leaf and the dashboard will:
  1. clean the photo (OpenCV preprocessing)
  2. classify it with the trained EfficientNet-B0 (cordana / healthy / pestalotiopsis / sigatoka)
  3. measure how much of the leaf is diseased and grade the severity
  4. show a Grad-CAM heatmap of what the model looked at
  5. give plain-language advice for the farmer
"""

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoImageProcessor, AutoModelForImageClassification

from background import remove_background
from gradcam import grad_cam, overlay_heatmap
from history_db import add_scan, clear_history, count_scans, get_history, init_db
from preprocess import preprocess_pil
from severity import compute_severity, make_overlay

# =====================================
# SETTINGS
# =====================================

MODEL_PATH = str(Path(__file__).resolve().parent / "banana_disease_model")

st.set_page_config(
    page_title="Banana Leaf Disease Detection",
    page_icon="🍌",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_db()

# =====================================
# DISEASE INFORMATION FOR FARMERS
# =====================================

DISEASE_INFO = {
    "healthy": {
        "title": "Healthy leaf",
        "level": "success",
        "summary": "No disease was detected on this leaf. Keep up the good work.",
        "steps": [
            "Keep monitoring your plants every week for early spots or yellowing.",
            "Maintain spacing between plants so leaves dry quickly after rain.",
            "Remove weeds and fallen leaves around the base of the plant.",
            "Keep watering and fertilising as usual.",
        ],
    },
    "cordana": {
        "title": "Cordana leaf spot",
        "level": "warning",
        "summary": "A fungal leaf spot disease. It spreads faster in wet, humid weather.",
        "steps": [
            "Cut off and destroy the most affected leaves (do not leave them in the field).",
            "Improve airflow by removing weeds and extra suckers.",
            "Avoid watering the leaves; water the soil instead.",
            "If spots keep spreading, ask your extension officer about a fungicide such as mancozeb or chlorothalonil.",
        ],
    },
    "pestalotiopsis": {
        "title": "Pestalotiopsis leaf spot",
        "level": "warning",
        "summary": "A fungal disease that causes brown spots, often after stress or damage.",
        "steps": [
            "Prune and destroy heavily spotted leaves.",
            "Reduce leaf wetness: avoid overhead irrigation and improve drainage.",
            "Keep the plant strong with balanced fertiliser and good spacing.",
            "For severe spread, ask your extension officer about a copper-based fungicide.",
        ],
    },
    "sigatoka": {
        "title": "Sigatoka (yellow / black leaf streak)",
        "level": "error",
        "summary": "A serious banana disease that can reduce yield quickly. Act early.",
        "steps": [
            "Remove and destroy leaves with many spots or streaks.",
            "Improve drainage and airflow around the plants.",
            "Contact your extension officer immediately; systemic fungicides (e.g. propiconazole) may be needed.",
            "Check nearby plants too - sigatoka spreads from plant to plant.",
        ],
    },
}

SEVERITY_ADVICE = {
    "None / trace": "Almost no diseased area. Keep monitoring.",
    "Mild": "Small affected area. Remove the affected leaves and monitor weekly.",
    "Moderate": "Treat soon and remove badly affected leaves to stop the spread.",
    "Severe": "Act immediately. Remove affected leaves and contact an extension officer.",
}

LEVEL_STYLE = {
    "success": st.success,
    "warning": st.warning,
    "error": st.error,
}

# =====================================
# MODEL LOADING
# =====================================


@st.cache_resource(show_spinner="Loading the banana disease model...")
def load_model():
    processor = AutoImageProcessor.from_pretrained(MODEL_PATH)
    model = AutoModelForImageClassification.from_pretrained(MODEL_PATH)
    model.eval()
    return processor, model


# =====================================
# ANALYSIS
# =====================================


def analyze(image: Image.Image, processor, model, do_remove_bg: bool) -> dict:
    """Run the full pipeline on one photo and return everything the UI needs."""
    bgr = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)

    bg_removed = False
    if do_remove_bg:
        cut = remove_background(bgr, mode="both")
        if cut is not bgr:
            bgr = cut
            bg_removed = True

    leaf_image = preprocess_pil(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    leaf_bgr = cv2.cvtColor(np.array(leaf_image), cv2.COLOR_RGB2BGR)

    to_tensor = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=processor.image_mean, std=processor.image_std),
    ])
    pixel_values = to_tensor(leaf_image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(pixel_values=pixel_values)

    probabilities = torch.nn.functional.softmax(outputs.logits, dim=1)[0]
    confidence, predicted_class = torch.max(probabilities, dim=0)

    predicted_label = model.config.id2label[predicted_class.item()]

    probs = {
        model.config.id2label[i]: float(probabilities[i]) * 100.0
        for i in range(len(probabilities))
    }

    seg = compute_severity(leaf_bgr)
    severity_img = make_overlay(leaf_bgr, seg["masks"])

    cam, _ = grad_cam(model, pixel_values, predicted_class.item())
    gradcam_img = overlay_heatmap(leaf_bgr, cam)

    return {
        "label": predicted_label,
        "confidence": confidence.item() * 100.0,
        "probs": probs,
        "severity_percent": seg["percent"],
        "severity_grade": seg["grade"],
        "reliable": seg["reliable"],
        "original": image.convert("RGB"),
        "preprocessed": leaf_image,
        "severity_img": cv2.cvtColor(severity_img, cv2.COLOR_BGR2RGB),
        "gradcam_img": cv2.cvtColor(gradcam_img, cv2.COLOR_BGR2RGB),
        "bg_removed": bg_removed,
    }


def add_to_history(name: str, result: dict, do_remove_bg: bool) -> None:
    add_scan(
        photo=name,
        prediction=result["label"],
        confidence=result["confidence"],
        diseased_area=result["severity_percent"],
        severity=result["severity_grade"],
        background_removed=do_remove_bg,
    )


# =====================================
# STYLE
# =====================================

st.markdown(
    """
    <style>
    .block-container { padding-top: 2rem; }
    .hero {
        background: linear-gradient(120deg, #1b5e20 0%, #2e7d32 60%, #388e3c 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.2rem;
    }
    .hero h1 { margin: 0; font-size: 2rem; }
    .hero p { margin: 0.35rem 0 0; opacity: 0.92; }
    div[data-testid="stMetric"] {
        background: rgba(46, 125, 50, 0.12);
        border: 1px solid rgba(46, 125, 50, 0.35);
        border-radius: 12px;
        padding: 0.8rem 1rem;
    }
    .advice-box {
        background: rgba(46, 125, 50, 0.10);
        border-left: 5px solid #2e7d32;
        border-radius: 8px;
        padding: 0.9rem 1.2rem;
        margin-top: 0.4rem;
    }
    .advice-box h4 { margin: 0 0 0.4rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# =====================================
# SIDEBAR
# =====================================

with st.sidebar:
    st.title("🍌 Banana Leaf Disease Detection")
    st.caption("A simple disease check for your banana plants.")

    st.subheader("Settings")
    do_remove_bg = st.toggle(
        "Remove background",
        value=False,
        help="Turn on for field photos with sky, soil or trees behind the leaf.",
    )
    show_gradcam = st.toggle("Show Grad-CAM heatmap", value=True)

    st.divider()
    st.subheader("Model")
    st.markdown(
        "- **EfficientNet-B0** (fine-tuned)\n"
        "- **Classes:** cordana, healthy, pestalotiopsis, sigatoka\n"
        "- **Input:** 224 × 224 leaf photo"
    )

    st.divider()
    st.subheader("Database")
    st.caption(f"{count_scans()} scans saved locally in `scan_history.db`.")

    st.divider()
    st.caption(
        "This tool supports your decision but does not replace an agriculture "
        "extension officer or a laboratory test."
    )

# =====================================
# SESSION STATE
# =====================================

if "result_key" not in st.session_state:
    st.session_state.result_key = None
if "result" not in st.session_state:
    st.session_state.result = None
if "photo_name" not in st.session_state:
    st.session_state.photo_name = ""

# =====================================
# HEADER
# =====================================

st.markdown(
    """
    <div class="hero">
        <h1>🍌 Banana Leaf Disease Detection</h1>
        <p>Upload a clear photo of a banana leaf and get a disease check in seconds.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

scan_tab, history_tab, help_tab = st.tabs(["🔍 Scan a leaf", "📋 Scan history", "ℹ️ How it works"])

# =====================================
# SCAN TAB
# =====================================

with scan_tab:
    processor, model = load_model()

    left, right = st.columns([1, 1.4], gap="large")

    with left:
        st.subheader("1. Add a photo")
        photo = st.file_uploader(
            "Choose a banana leaf photo",
            type=["jpg", "jpeg", "png", "webp"],
        )

        st.info(
            "Tips for a good photo:\n\n"
            "- Fill the frame with one leaf\n"
            "- Use daylight, avoid shadows and glare\n"
            "- Keep the leaf in focus\n"
            "- For field photos, turn on **Remove background** in the sidebar"
        )

    with right:
        st.subheader("2. Result")

        if photo is None:
            st.session_state.result = None
            st.session_state.result_key = None
            st.markdown(
                '<div class="advice-box"><h4>Waiting for a photo</h4>'
                "Upload a banana leaf photo on the left to see the disease check.</div>",
                unsafe_allow_html=True,
            )
        else:
            data = photo.getvalue()
            photo_name = getattr(photo, "name", "uploaded_leaf.jpg")
            result_key = hashlib.md5(data + str(do_remove_bg).encode()).hexdigest()

            if st.session_state.result_key != result_key:
                with st.spinner("Checking the leaf..."):
                    result = analyze(
                        Image.open(photo).convert("RGB"),
                        processor,
                        model,
                        do_remove_bg,
                    )
                st.session_state.result_key = result_key
                st.session_state.result = result
                st.session_state.photo_name = photo_name
                add_to_history(photo_name, result, do_remove_bg)

            result = st.session_state.result
            label = result["label"]
            info = DISEASE_INFO.get(label, {
                "title": label,
                "level": "warning",
                "summary": "The model found a condition it could not map to advice.",
                "steps": ["Ask your local agriculture extension officer for help."],
            })

            render_advice = LEVEL_STYLE.get(info["level"], st.warning)
            render_advice(f"**{info['title']}** - {info['summary']}")

            m1, m2 = st.columns(2)
            m1.metric("Prediction", info["title"])
            m2.metric("Confidence", f"{result['confidence']:.1f}%")

            m3, m4 = st.columns(2)
            m3.metric("Severity grade", result["severity_grade"])
            m4.metric("Diseased area", f"{result['severity_percent']:.1f}%")

            if not result["reliable"]:
                st.warning(
                    "Very little leaf was detected in this photo. Move closer and "
                    "upload a clearer photo for a more reliable result."
                )
            if label == "healthy" and result["severity_percent"] > 5:
                st.info(
                    "The model says healthy, but the colour check found discoloured "
                    "areas. Keep an eye on this leaf."
                )
            if result["bg_removed"]:
                st.caption("Background was removed before analysis.")

            st.caption(SEVERITY_ADVICE.get(result["severity_grade"], ""))

            st.markdown("**What to do next**")
            for step in info["steps"]:
                st.markdown(f"- {step}")

            st.divider()
            st.markdown("**Disease confidence**")
            prob_df = (
                pd.DataFrame(
                    {"Disease": list(result["probs"].keys()),
                     "Confidence %": list(result["probs"].values())}
                )
                .sort_values("Confidence %", ascending=False)
                .reset_index(drop=True)
            )
            st.bar_chart(
                prob_df,
                x="Disease",
                y="Confidence %",
                horizontal=True,
                height=240,
            )

    if st.session_state.result is not None:
        result = st.session_state.result
        st.divider()
        st.subheader("3. Visual explanation")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.image(
                result["original"],
                caption="Original photo",
                width="stretch",
            )
        with c2:
            st.image(
                result["preprocessed"],
                caption="Preprocessed leaf (model input)",
                width="stretch",
            )
        with c3:
            st.image(
                result["severity_img"],
                caption=f"Severity map - {result['severity_grade']} "
                        f"({result['severity_percent']:.1f}% diseased)",
                width="stretch",
            )
        with c4:
            if show_gradcam:
                st.image(
                    result["gradcam_img"],
                    caption="Grad-CAM - red shows where the model looked",
                    width="stretch",
                )
            else:
                st.markdown(
                    '<div class="advice-box">Grad-CAM is hidden. Turn it on in the sidebar.</div>',
                    unsafe_allow_html=True,
                )

        st.caption(
            "Green = healthy tissue, red = diseased tissue in the severity map. "
            "The Grad-CAM heatmap is only an explanation of the model, not a diagnosis."
        )

# =====================================
# HISTORY TAB
# =====================================

with history_tab:
    st.subheader("Your scans")
    history_df = get_history()

    if history_df.empty:
        st.info("No scans yet. Analyse a leaf to start your history.")
    else:
        st.dataframe(history_df, width="stretch", hide_index=True)

        c1, c2 = st.columns([1, 4])
        with c1:
            st.download_button(
                "Download CSV",
                history_df.to_csv(index=False).encode("utf-8"),
                file_name="banana_scan_history.csv",
                mime="text/csv",
                width="stretch",
            )
        with c2:
            if st.button("Clear history"):
                clear_history()
                st.rerun()

        total = len(history_df)
        unhealthy = int((history_df["Prediction"] != "healthy").sum())
        h1, h2, h3 = st.columns(3)
        h1.metric("Scans", total)
        h2.metric("Unhealthy leaves", unhealthy)
        h3.metric("Healthy leaves", total - unhealthy)

        st.caption(
            f"History is saved in the local SQLite database "
            f"`scan_history.db` ({total} records)."
        )

# =====================================
# HELP TAB
# =====================================

with help_tab:
    st.subheader("How the check works")
    st.markdown(
        """
        1. **Preprocessing** - the photo is resized, denoised, contrast-balanced
           (CLAHE) and sharpened with OpenCV, so field photos look like the
           training photos.
        2. **Classification** - a fine-tuned **EfficientNet-B0** predicts one of four
           classes: cordana, healthy, pestalotiopsis or sigatoka.
        3. **Severity** - colour segmentation (HSV) finds the leaf and the
           discoloured tissue inside it, then reports the diseased area as a
           percentage of the leaf.
        4. **Grad-CAM** - shows which parts of the leaf influenced the model's
           decision, so you can sanity-check the result.
        """
    )

    st.subheader("How to read the severity grade")
    st.markdown(
        """
        | Diseased area | Grade | What it means |
        |---|---|---|
        | below 1% | None / trace | Keep monitoring |
        | 1 - 10% | Mild | Remove affected leaves |
        | 10 - 30% | Moderate | Treat soon |
        | above 30% | Severe | Act immediately |
        """
    )

    st.subheader("Important")
    st.caption(
        "This dashboard is a decision-support tool built for a mini project. "
        "It can be wrong, especially in poor light or with cluttered backgrounds. "
        "Always confirm serious disease with your local agriculture extension officer."
    )
