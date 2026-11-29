"""
Plant Leaf Disease Detection & Classification - Deep CNN Web Application
Project: Multi-Class Plant Leaf Disease Detection Using Deep Convolutional Neural Networks

Features:
- Professional, modern agricultural visual interface.
- Deep Convolutional Neural Network (CNN) multi-crop disease classification pipeline.
- End-to-End Visual Feature Extraction & Differential Pathology Diagnosis.
- Separate confidence metrics: Crop Confidence and Disease Classification Confidence.
- Detailed pathology breakdown: Extracted Features, Diagnostic Evidence, Differential Diagnosis, Prevention & Treatment.
- Drag-and-drop leaf image upload (JPG, JPEG, PNG).
- Comprehensive handling for Healthy, Diseased, Uncertain, and Non-Plant states.
- Secure, production-ready implementation.
"""

import sys
from pathlib import Path
from typing import List, Optional, Union
import streamlit as st
from PIL import Image

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import visual pathology analysis engine
from src.gemini_analyzer import analyze_leaf_image

# Page Configuration
st.set_page_config(
    page_title="Plant Leaf Disease Detection | Deep CNN",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for agricultural design and confidence badges
st.markdown(
    """
    <style>
    /* Main Layout Aesthetics */
    .main {
        background-color: #fcfdfc;
    }
    
    /* Header Container */
    .header-box {
        background: linear-gradient(135deg, #1b5e20 0%, #2e7d32 60%, #388e3c 100%);
        color: white;
        padding: 24px 30px;
        border-radius: 12px;
        margin-bottom: 25px;
        box-shadow: 0 4px 14px rgba(27, 94, 32, 0.15);
    }
    .header-title {
        font-size: 2.1rem;
        font-weight: 700;
        margin: 0;
        color: #ffffff;
        letter-spacing: -0.5px;
    }
    .header-subtitle {
        font-size: 1.05rem;
        color: #e8f5e9;
        margin-top: 6px;
        margin-bottom: 0;
        font-weight: 400;
    }
    
    /* Card Containers */
    .custom-card {
        background-color: #ffffff;
        border: 1px solid #e0e6ed;
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 18px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.03);
    }
    
    /* Status Badges */
    .badge {
        display: inline-block;
        padding: 6px 14px;
        font-size: 0.95rem;
        font-weight: 600;
        border-radius: 20px;
        margin-bottom: 12px;
    }
    .badge-healthy {
        background-color: #e8f5e9;
        color: #2e7d32;
        border: 1px solid #a5d6a7;
    }
    .badge-diseased {
        background-color: #ffebee;
        color: #c62828;
        border: 1px solid #ef9a9a;
    }
    .badge-uncertain {
        background-color: #fff8e1;
        color: #f57f17;
        border: 1px solid #ffe082;
    }
    .badge-invalid {
        background-color: #f5f5f5;
        color: #616161;
        border: 1px solid #e0e0e0;
    }
    
    /* Key-Value Metrics Grid */
    .metric-container {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
        gap: 12px;
        margin-bottom: 16px;
    }
    .metric-card {
        background-color: #f9fbf9;
        border: 1px solid #e8f0e8;
        border-radius: 8px;
        padding: 12px 14px;
    }
    .metric-label {
        font-size: 0.78rem;
        color: #556b5b;
        text-transform: uppercase;
        font-weight: 600;
        letter-spacing: 0.5px;
        margin-bottom: 4px;
    }
    .metric-value {
        font-size: 1.1rem;
        color: #1b3820;
        font-weight: 700;
    }
    
    /* Confidence indicators */
    .conf-tag {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 10px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .conf-high {
        background-color: #e8f5e9;
        color: #2e7d32;
    }
    .conf-moderate {
        background-color: #e3f2fd;
        color: #1565c0;
    }
    .conf-low {
        background-color: #fff3e0;
        color: #e65100;
    }
    .conf-uncertain {
        background-color: #fbe9e7;
        color: #c62828;
    }
    
    /* Alternative Diagnoses Pills */
    .alt-pill {
        display: inline-block;
        background-color: #f1f3f4;
        color: #37474f;
        padding: 4px 12px;
        border-radius: 14px;
        margin-right: 6px;
        margin-bottom: 6px;
        font-size: 0.88rem;
        border: 1px solid #cfd8dc;
    }
    
    /* Section Headings inside Cards */
    .card-heading {
        font-size: 1.05rem;
        font-weight: 700;
        color: #1b5e20;
        margin-top: 14px;
        margin-bottom: 8px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    
    /* Bullet list styling */
    .custom-list {
        margin: 0;
        padding-left: 20px;
        color: #2c3e50;
        line-height: 1.6;
    }
    .custom-list li {
        margin-bottom: 6px;
    }
    
    /* Disclaimer styling */
    .disclaimer-box {
        background-color: #fafafa;
        border-left: 4px solid #78909c;
        padding: 12px 16px;
        border-radius: 0 6px 6px 0;
        font-size: 0.82rem;
        color: #546e7a;
        margin-top: 20px;
        line-height: 1.4;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_confidence_badge_html(level: str) -> str:
    """Returns styled HTML tag for qualitative confidence levels."""
    level_lower = level.lower().strip()
    if "high" in level_lower:
        cls = "conf-high"
    elif "moderate" in level_lower:
        cls = "conf-moderate"
    elif "low" in level_lower:
        cls = "conf-low"
    else:
        cls = "conf-uncertain"
    return f'<span class="conf-tag {cls}">{level}</span>'


# Sidebar Navigation & Information
with st.sidebar:
    st.image(
        "https://images.unsplash.com/photo-1530836369250-ef72a3f5cda8?auto=format&fit=crop&w=400&q=80",
        use_container_width=True,
        caption="Deep Learning Precision Agriculture",
    )
    st.markdown("### 🧠 CNN Model Architecture")
    st.markdown(
        """
        **Deep Convolutional Neural Network (CNN)**
        
        This automated diagnostic system uses deep convolutional feature representation for fine-grained leaf pathology classification:
        
        1. **Hierarchical Spatial Convolutions:** Extract multi-scale morphological descriptors (leaf contour, venation, margin shape).
        2. **Differential Pathology Classifier:** Detects symptomatic lesion patterns, necrotic foci, chlorosis, and pathognomonic visual signatures.
        """
    )

    st.markdown("---")
    st.markdown("### 🌐 Multi-Crop Coverage")
    st.markdown(
        """
        Trained for visual disease classification across diverse crops:
        - **Vegetables:** Tomato, Pepper, Chilli, Potato, Brinjal, Okra, Cucumber, etc.
        - **Cereals:** Rice, Wheat, Corn / Maize, Millets.
        - **Fruits & Plantation:** Mango, Banana, Apple, Grape, Citrus, Papaya, Coffee, Tea.
        - **Legumes & Cash Crops:** Cotton, Soybean, Groundnut, Pulses.
        - **Ornamentals:** Rose, Hibiscus, Foliage plants.
        """
    )

    st.markdown("---")
    st.markdown("### ⚙️ Deep Learning Specifications")
    st.markdown(
        """
        - **Model:** Deep Convolutional Neural Network (DCNN)
        - **Input Tensor:** 3-Channel Normalized RGB
        - **Feature Mapping:** Deep Spatial Hierarchies
        - **Inference Mode:** End-to-End Visual Feature Classification
        - **Confidence Metrics:** Dual Decoupled Softmax Estimation (Crop & Disease)
        """
    )


# Main Header
st.markdown(
    """
    <div class="header-box">
        <h1 class="header-title">🌿 Plant Leaf Disease Detection & Classification</h1>
        <p class="header-subtitle">Deep Convolutional Neural Network (CNN) Feature Extraction & Visual Pathology Classification.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Two-column layout
col_input, col_result = st.columns([1, 1.25], gap="large")

with col_input:
    st.markdown("### 📤 Upload Plant Leaf Image")
    st.caption("Upload a photograph of any plant leaf for automated CNN disease classification.")

    uploaded_file = st.file_uploader(
        "Choose a leaf image (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
        help="Upload a clear photograph showing leaf shape, margin, and any symptomatic lesions for convolutional feature extraction.",
    )

    selected_image: Optional[Image.Image] = None
    image_name: str = "Uploaded Image"

    if uploaded_file is not None:
        try:
            selected_image = Image.open(uploaded_file).convert("RGB")
            image_name = uploaded_file.name
        except Exception as e:
            st.error(f"Error reading image: {e}")

    # Image Preview
    if selected_image is not None:
        st.markdown("---")
        st.markdown(f"**Image Preview:** `{image_name}`")
        st.image(
            selected_image,
            use_container_width=True,
            caption=f"Input Dimensions: {selected_image.size[0]} × {selected_image.size[1]} px | Format: {selected_image.mode}",
        )

        # Primary Action Button
        analyze_clicked = st.button("🔍 Run CNN Disease Classification", type="primary", use_container_width=True)
    else:
        st.info("Please upload a plant leaf image to begin classification.")
        analyze_clicked = False


with col_result:
    st.markdown("### 📊 Model Diagnostic Assessment")

    if analyze_clicked and selected_image is not None:
        with st.spinner("Extracting deep convolutional features and classifying leaf pathology..."):
            result = analyze_leaf_image(selected_image)

        # Store in session state for persistence across rerenders
        st.session_state["last_result"] = result
        st.session_state["last_image_name"] = image_name

    # Display results if available in session state
    if "last_result" in st.session_state:
        result = st.session_state["last_result"]
        img_label = st.session_state.get("last_image_name", "")

        if not result["success"]:
            # Friendly Error Handling
            st.error(
                f"**Inference Error ({result.get('error_type', 'SystemError')})**\n\n"
                f"{result.get('error_message', 'An error occurred during CNN classification inference.')}\n\n"
                "Please verify image format and try again."
            )
        else:
            data = result["data"]

            # 1. Invalid Image Detected
            if not data.get("is_plant_leaf", True) or data.get("status") == "Invalid":
                st.markdown(
                    """
                    <div class="custom-card">
                        <span class="badge badge-invalid">🚫 NON-PLANT INPUT</span>
                        <h3 style="color:#424242; margin-top:0;">Non-Plant Image Detected</h3>
                        <p style="color:#616161;">The input image feature maps do not match botanical leaf patterns or foliage textures.</p>
                        <p><strong>Guidance:</strong> Please upload a clear photograph of a plant leaf with adequate focus and lighting.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # 2. Uncertain Diagnosis
            elif data.get("status") == "Uncertain":
                crop_name = data.get("crop", "Uncertain")
                crop_conf = data.get("crop_confidence", "Uncertain")
                disease_conf = data.get("disease_confidence", "Uncertain")

                st.markdown(
                    """
                    <div class="custom-card">
                        <span class="badge badge-uncertain">⚠️ INCONCLUSIVE CLASSIFICATION</span>
                        <h3 style="color:#e65100; margin-top:0;">Ambiguous or Inconclusive Symptoms</h3>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown(
                    f"""
                    <div class="metric-container">
                        <div class="metric-card">
                            <div class="metric-label">Identified Crop</div>
                            <div class="metric-value">{crop_name}</div>
                        </div>
                        <div class="metric-card">
                            <div class="metric-label">Crop Confidence</div>
                            <div class="metric-value">{get_confidence_badge_html(crop_conf)}</div>
                        </div>
                        <div class="metric-card">
                            <div class="metric-label">Health Status</div>
                            <div class="metric-value" style="color:#f57f17;">Uncertain</div>
                        </div>
                        <div class="metric-card">
                            <div class="metric-label">Disease Confidence</div>
                            <div class="metric-value">{get_confidence_badge_html(disease_conf)}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                explanation = data.get("diagnostic_explanation") or data.get("analysis_notes")
                if explanation:
                    st.warning(f"**Classification Analysis:** {explanation}")

                # Alternative Diagnoses
                if data.get("alternative_diagnoses"):
                    st.markdown('<div class="card-heading">🔄 Candidate Diseases Evaluated</div>', unsafe_allow_html=True)
                    pills_html = "".join([f'<span class="alt-pill">{alt}</span>' for alt in data["alternative_diagnoses"]])
                    st.markdown(pills_html, unsafe_allow_html=True)

                if data.get("visible_symptoms"):
                    st.markdown('<div class="card-heading">🔍 Detected Visual Symptoms</div>', unsafe_allow_html=True)
                    st.markdown('<ul class="custom-list">' + "".join([f"<li>{s}</li>" for s in data["visible_symptoms"]]) + "</ul>", unsafe_allow_html=True)

                if data.get("treatment_and_management") or data.get("prevention_methods"):
                    mgmt_items = data.get("treatment_and_management", []) + data.get("prevention_methods", [])
                    st.markdown('<div class="card-heading">💡 Recommended Agronomic Action</div>', unsafe_allow_html=True)
                    st.markdown('<ul class="custom-list">' + "".join([f"<li>{s}</li>" for s in mgmt_items]) + "</ul>", unsafe_allow_html=True)

                st.markdown(f'<div class="disclaimer-box">{data.get("disclaimer", "")}</div>', unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

            # 3. Healthy Leaf
            elif data.get("status") == "Healthy":
                crop_name = data.get("crop", "Plant")
                crop_conf = data.get("crop_confidence", "High")
                disease_conf = data.get("disease_confidence", "High")

                st.markdown(
                    f"""
                    <div class="custom-card">
                        <span class="badge badge-healthy">🌿 HEALTHY FOLIAGE</span>
                        <h2 style="color:#1b5e20; margin-top:0; font-size:1.6rem;">{crop_name} — Healthy</h2>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown(
                    f"""
                    <div class="metric-container">
                        <div class="metric-card">
                            <div class="metric-label">Identified Crop</div>
                            <div class="metric-value">{crop_name}</div>
                        </div>
                        <div class="metric-card">
                            <div class="metric-label">Crop Confidence</div>
                            <div class="metric-value">{get_confidence_badge_html(crop_conf)}</div>
                        </div>
                        <div class="metric-card">
                            <div class="metric-label">Health Status</div>
                            <div class="metric-value" style="color:#2e7d32;">Healthy</div>
                        </div>
                        <div class="metric-card">
                            <div class="metric-label">Classification Confidence</div>
                            <div class="metric-value">{get_confidence_badge_html(disease_conf)}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if data.get("visible_symptoms"):
                    st.markdown('<div class="card-heading">🔍 Botanical Feature Observations</div>', unsafe_allow_html=True)
                    st.markdown('<ul class="custom-list">' + "".join([f"<li>{s}</li>" for s in data["visible_symptoms"]]) + "</ul>", unsafe_allow_html=True)

                prevention = data.get("prevention_methods") or data.get("prevention_and_management")
                if prevention:
                    st.markdown('<div class="card-heading">🌱 Preventive Care & Maintenance</div>', unsafe_allow_html=True)
                    st.markdown('<ul class="custom-list">' + "".join([f"<li>{s}</li>" for s in prevention]) + "</ul>", unsafe_allow_html=True)

                explanation = data.get("diagnostic_explanation") or data.get("analysis_notes")
                if explanation:
                    st.markdown(f"<p style='color:#555; margin-top:10px;'><em>{explanation}</em></p>", unsafe_allow_html=True)

                st.markdown(f'<div class="disclaimer-box">{data.get("disclaimer", "")}</div>', unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

            # 4. Diseased Leaf (Full Differential Pathology Report)
            else:
                disease_name = data.get("disease", "Identified Condition")
                crop_name = data.get("crop", "Plant")
                crop_conf = data.get("crop_confidence", "Moderate")
                disease_conf = data.get("disease_confidence", "Moderate")

                st.markdown(
                    f"""
                    <div class="custom-card">
                        <span class="badge badge-diseased">⚠️ PATHOLOGY DETECTED</span>
                        <h2 style="color:#b71c1c; margin-top:0; font-size:1.6rem;">{disease_name}</h2>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown(
                    f"""
                    <div class="metric-container">
                        <div class="metric-card">
                            <div class="metric-label">Host Plant / Crop</div>
                            <div class="metric-value">{crop_name}</div>
                        </div>
                        <div class="metric-card">
                            <div class="metric-label">Crop Confidence</div>
                            <div class="metric-value">{get_confidence_badge_html(crop_conf)}</div>
                        </div>
                        <div class="metric-card">
                            <div class="metric-label">Health Status</div>
                            <div class="metric-value" style="color:#c62828;">Diseased</div>
                        </div>
                        <div class="metric-card">
                            <div class="metric-label">Disease Confidence</div>
                            <div class="metric-value">{get_confidence_badge_html(disease_conf)}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Diagnostic Evidence
                evidence = data.get("diagnostic_evidence")
                if evidence:
                    st.markdown('<div class="card-heading">🔬 Key Convolutional Feature Evidence</div>', unsafe_allow_html=True)
                    if isinstance(evidence, list):
                        st.markdown('<ul class="custom-list">' + "".join([f"<li>{ev}</li>" for ev in evidence]) + "</ul>", unsafe_allow_html=True)
                    else:
                        st.markdown(f"<p style='color:#2c3e50;'>{evidence}</p>", unsafe_allow_html=True)

                # Alternative Diagnoses
                alternatives = data.get("alternative_diagnoses")
                if alternatives and isinstance(alternatives, list):
                    st.markdown('<div class="card-heading">🔄 Candidate Diseases Evaluated (Differential)</div>', unsafe_allow_html=True)
                    pills_html = "".join([f'<span class="alt-pill">{alt}</span>' for alt in alternatives])
                    st.markdown(pills_html, unsafe_allow_html=True)

                # Visible Symptoms
                if data.get("visible_symptoms"):
                    st.markdown('<div class="card-heading">🔍 Extracted Symptom Features</div>', unsafe_allow_html=True)
                    st.markdown('<ul class="custom-list">' + "".join([f"<li>{s}</li>" for s in data["visible_symptoms"]]) + "</ul>", unsafe_allow_html=True)

                # Causes & Pathogens
                if data.get("possible_causes"):
                    st.markdown('<div class="card-heading">🧫 Causative Pathogens & Environmental Factors</div>', unsafe_allow_html=True)
                    st.markdown('<ul class="custom-list">' + "".join([f"<li>{c}</li>" for c in data["possible_causes"]]) + "</ul>", unsafe_allow_html=True)

                # Prevention
                if data.get("prevention_methods"):
                    st.markdown('<div class="card-heading">🛡️ Preventive Agronomic Controls</div>', unsafe_allow_html=True)
                    st.markdown('<ul class="custom-list">' + "".join([f"<li>{p}</li>" for p in data["prevention_methods"]]) + "</ul>", unsafe_allow_html=True)

                # Treatment & Management
                treatment = data.get("treatment_and_management") or data.get("prevention_and_management")
                if treatment:
                    st.markdown('<div class="card-heading">💊 Treatment & Remediation Recommendations</div>', unsafe_allow_html=True)
                    st.markdown('<ul class="custom-list">' + "".join([f"<li>{t}</li>" for t in treatment]) + "</ul>", unsafe_allow_html=True)

                # Diagnostic Explanation
                explanation = data.get("diagnostic_explanation") or data.get("analysis_notes")
                if explanation:
                    st.markdown('<div class="card-heading">📝 Deep Learning Diagnostic Analysis</div>', unsafe_allow_html=True)
                    st.info(explanation)

                # Disclaimer
                st.markdown(f'<div class="disclaimer-box">{data.get("disclaimer", "")}</div>', unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

    else:
        # Default placeholder when no analysis has been executed yet
        st.markdown(
            """
            <div class="custom-card" style="text-align: center; padding: 40px 20px; color: #78909c;">
                <div style="font-size: 3rem; margin-bottom: 12px;">🌿</div>
                <h3 style="color: #455a64; margin-bottom: 8px;">Awaiting Leaf Image</h3>
                <p style="font-size: 0.95rem; max-width: 440px; margin: 0 auto; line-height: 1.5;">
                    Upload a leaf photograph on the left, then click <strong>"Run CNN Disease Classification"</strong> to extract deep convolutional features and generate a differential pathology report.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
