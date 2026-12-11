"""
Indian Bovine Breed Classifier — Streamlit App
================================================
Run:  streamlit run app.py
"""

import os
import numpy as np
import cv2
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from skimage.feature import hog, local_binary_pattern

import timm
import streamlit as st

# ──────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(BASE_DIR, "all_outputs (1)")
MODELS_DIR  = os.path.join(OUTPUTS_DIR, "models")
PLOTS_DIR   = os.path.join(OUTPUTS_DIR, "plots")
TSNE_DIR    = os.path.join(OUTPUTS_DIR, "tsne")

# ──────────────────────────────────────────────────────────────────────
# Config (matches the notebook exactly)
# ──────────────────────────────────────────────────────────────────────
BREEDS = [
    "Ayrshire", "Brown Swiss", "Gir", "Hallikar", "Holstein Friesian",
    "Jersey", "Kankrej", "Murrah", "Nagpuri", "Ongole",
    "Red Dane", "Red Sindhi", "Sahiwal", "Tharparkar",
]
NUM_CLASSES = 14
IMG_SIZE    = 224
MEAN        = [0.485, 0.456, 0.406]
STD         = [0.229, 0.224, 0.225]
HOG_ORI     = 9
HOG_PPC     = (8, 8)
HOG_CPB     = (2, 2)
LBP_R       = 1
LBP_P       = 8
EFF_NAME    = "efficientnet_b3"
DEN_NAME    = "densenet121"
MOB_NAME    = "mobilenetv2_100"
HIDDEN_DIM  = 512
DROPOUT     = 0.40
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_ACCS = {
    "EfficientNet-B3": 67.13,
    "DenseNet-121":    68.33,
    "MobileNetV2":     66.14,
    "HybridNet":       66.53,
    "Ensemble":        None,   # filled at runtime
}

CKPT_MAP = {
    "EfficientNet-B3": "efficientnet_b3.pth",
    "DenseNet-121":    "densenet121.pth",
    "MobileNetV2":     "mobilenetv2.pth",
    "HybridNet":       "hybrid_net.pth",
}

# ──────────────────────────────────────────────────────────────────────
# Preprocessing
# ──────────────────────────────────────────────────────────────────────
def _imread_bytes(img_bytes):
    arr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        img = np.array(Image.open(__import__("io").BytesIO(img_bytes)).convert("RGB"))
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img

def apply_clahe(img_bgr):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

def get_eval_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])

def extract_hog(gray):
    img  = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
    feat = hog(img, orientations=HOG_ORI, pixels_per_cell=HOG_PPC,
               cells_per_block=HOG_CPB, block_norm="L2-Hys",
               transform_sqrt=True, feature_vector=True)
    return feat.astype(np.float32)

def extract_lbp(gray, n_bins=256):
    img  = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
    lbp  = local_binary_pattern(img, P=LBP_P, R=LBP_R, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
    return hist.astype(np.float32)

def extract_cv_features(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    vec  = np.concatenate([extract_hog(gray), extract_lbp(gray)])
    return (vec / (np.linalg.norm(vec) + 1e-8)).astype(np.float32)

# ──────────────────────────────────────────────────────────────────────
# Model definitions
# ──────────────────────────────────────────────────────────────────────
class CNNClassifier(nn.Module):
    def __init__(self, backbone, feat_dim, num_classes=NUM_CLASSES,
                 hidden_dim=HIDDEN_DIM, dropout=DROPOUT):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
    def forward(self, x):
        return self.head(self.backbone(x))

class HybridClassifier(nn.Module):
    def __init__(self, cv_dim, cnn_dim, num_classes=NUM_CLASSES,
                 hidden_dim=HIDDEN_DIM, dropout=DROPOUT):
        super().__init__()
        self.cv_proj = nn.Sequential(
            nn.Linear(cv_dim, hidden_dim), nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True), nn.Dropout(dropout))
        self.cnn_proj = nn.Sequential(
            nn.Linear(cnn_dim, hidden_dim), nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True), nn.Dropout(dropout))
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes))
    def forward(self, cv_feat, cnn_feat):
        return self.classifier(
            torch.cat([self.cv_proj(cv_feat), self.cnn_proj(cnn_feat)], dim=1))

class HybridNet(nn.Module):
    def __init__(self, eff_bb, eff_dim, den_bb, den_dim, cv_dim,
                 num_classes=NUM_CLASSES):
        super().__init__()
        self.eff  = eff_bb
        self.den  = den_bb
        self.head = HybridClassifier(cv_dim=cv_dim,
                                     cnn_dim=eff_dim + den_dim,
                                     num_classes=num_classes)
    def forward(self, images, cv_feats):
        cnn = torch.cat([self.eff(images), self.den(images)], dim=1)
        return self.head(cv_feats, cnn)

# ──────────────────────────────────────────────────────────────────────
# Model loading (cached)
# ──────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading models…")
def load_all_models():
    cv_dim = 26500   # HOG (26244) + LBP (256) = 26500 as in the notebook

    # EfficientNet-B3
    eff_bb = timm.create_model(EFF_NAME, pretrained=False, num_classes=0, global_pool="avg")
    eff_model = CNNClassifier(eff_bb, eff_bb.num_features).to(DEVICE)
    eff_ckpt  = torch.load(os.path.join(MODELS_DIR, "efficientnet_b3.pth"), map_location=DEVICE)
    eff_model.load_state_dict(eff_ckpt["model_state"])
    eff_model.eval()

    # DenseNet-121
    den_bb = timm.create_model(DEN_NAME, pretrained=False, num_classes=0, global_pool="avg")
    den_model = CNNClassifier(den_bb, den_bb.num_features).to(DEVICE)
    den_ckpt  = torch.load(os.path.join(MODELS_DIR, "densenet121.pth"), map_location=DEVICE)
    den_model.load_state_dict(den_ckpt["model_state"])
    den_model.eval()

    # MobileNetV2
    mob_bb = timm.create_model(MOB_NAME, pretrained=False, num_classes=0, global_pool="avg")
    mob_model = CNNClassifier(mob_bb, mob_bb.num_features).to(DEVICE)
    mob_ckpt  = torch.load(os.path.join(MODELS_DIR, "mobilenetv2.pth"), map_location=DEVICE)
    mob_model.load_state_dict(mob_ckpt["model_state"])
    mob_model.eval()

    # HybridNet
    eff_bb2 = timm.create_model(EFF_NAME, pretrained=False, num_classes=0, global_pool="avg")
    den_bb2 = timm.create_model(DEN_NAME, pretrained=False, num_classes=0, global_pool="avg")
    hyb_model = HybridNet(eff_bb2, eff_bb2.num_features,
                          den_bb2, den_bb2.num_features, cv_dim).to(DEVICE)
    hyb_ckpt  = torch.load(os.path.join(MODELS_DIR, "hybrid_net.pth"), map_location=DEVICE)
    hyb_model.load_state_dict(hyb_ckpt["model_state"])
    hyb_model.eval()

    return {
        "EfficientNet-B3": (eff_model, False),
        "DenseNet-121":    (den_model, False),
        "MobileNetV2":     (mob_model, False),
        "HybridNet":       (hyb_model, True),
    }

# ──────────────────────────────────────────────────────────────────────
# Inference
# ──────────────────────────────────────────────────────────────────────
@torch.no_grad()
def predict(model, is_hybrid, img_bytes):
    raw_bgr   = _imread_bytes(img_bytes)
    clahe_bgr = apply_clahe(raw_bgr)
    img_pil   = Image.fromarray(cv2.cvtColor(clahe_bgr, cv2.COLOR_BGR2RGB))
    tensor    = get_eval_transform()(img_pil).unsqueeze(0).to(DEVICE)
    if is_hybrid:
        cv_feat = extract_cv_features(raw_bgr)
        cv_t    = torch.from_numpy(cv_feat).unsqueeze(0).to(DEVICE)
        logits  = model(tensor, cv_t)
    else:
        logits  = model(tensor)
    return F.softmax(logits, dim=1).cpu().numpy()[0]

# ──────────────────────────────────────────────────────────────────────
# Page helpers
# ──────────────────────────────────────────────────────────────────────
def show_predict_page(models):
    st.header("🔍 Predict Breed")
    st.write("Upload a photo of a cow or buffalo to identify its breed.")

    col1, col2 = st.columns([1, 1])
    with col1:
        model_choice = st.selectbox(
            "Select model",
            ["Ensemble (all 4 models)", "EfficientNet-B3",
             "DenseNet-121", "MobileNetV2", "HybridNet"],
        )
    with col2:
        uploaded = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"])

    if uploaded is None:
        st.info("👆 Upload an image to get started.")
        return

    img_bytes = uploaded.getvalue()
    st.image(img_bytes, caption="Uploaded image", use_container_width=True)

    if st.button("🚀 Predict", type="primary", use_container_width=True):
        with st.spinner("Running inference…"):
            if model_choice.startswith("Ensemble"):
                all_probs = []
                for name, (m, hy) in models.items():
                    all_probs.append(predict(m, hy, img_bytes))
                probs = np.mean(all_probs, axis=0)
                used  = "Ensemble (soft voting)"
            else:
                m, hy = models[model_choice]
                probs = predict(m, hy, img_bytes)
                used  = model_choice

        top_idx  = int(np.argmax(probs))
        top_conf = probs[top_idx] * 100

        st.success(f"Model used: **{used}**")
        st.markdown(f"## 🏆 Predicted breed: **{BREEDS[top_idx]}**")
        st.metric("Confidence", f"{top_conf:.1f}%")

        st.write("---")
        st.write("#### Probabilities for all 14 breeds")
        order = np.argsort(probs)[::-1]
        for i in order:
            pct = float(probs[i]) * 100
            st.write(f"**{BREEDS[i]}**")
            st.progress(float(probs[i]), text=f"{pct:.1f}%")


def show_results_page():
    st.header("📊 Training Results")

    st.subheader("Model Accuracies")
    col1, col2, col3, col4 = st.columns(4)
    for col, (name, acc) in zip(
        [col1, col2, col3, col4],
        [("EfficientNet-B3", 67.13), ("DenseNet-121", 68.33),
         ("MobileNetV2", 66.14), ("HybridNet", 66.53)]
    ):
        col.metric(name, f"{acc:.2f}%")

    tab1, tab2 = st.tabs(["📈 Training Curves", "🔲 Confusion Matrices"])

    with tab1:
        curve_files = {
            "EfficientNet-B3": "curves_efficientnet-b3.png",
            "DenseNet-121":    "curves_densenet-121.png",
            "MobileNetV2":     "curves_mobilenetv2.png",
            "HybridNet":       "curves_hybridnet.png",
        }
        for name, fname in curve_files.items():
            path = os.path.join(PLOTS_DIR, fname)
            if os.path.exists(path):
                st.write(f"**{name}**")
                st.image(path, use_container_width=True)
            else:
                st.warning(f"Plot not found: {fname}")

    with tab2:
        cm_files = {
            "EfficientNet-B3": "cm_efficientnet_b3.png",
            "DenseNet-121":    "cm_densenet_121.png",
            "MobileNetV2":     "cm_mobilenetv2.png",
            "HybridNet":       "cm_hybridnet.png",
            "Ensemble":        "cm_ensemble.png",
        }
        for name, fname in cm_files.items():
            path = os.path.join(PLOTS_DIR, fname)
            if os.path.exists(path):
                st.write(f"**{name}**")
                st.image(path, use_container_width=True)
            else:
                st.warning(f"Plot not found: {fname}")


def show_tsne_page():
    st.header("🗺️ t-SNE Feature Space")
    st.write(
        "t-SNE projection of EfficientNet-B3 feature vectors on the validation set. "
        "Each point is one image; colour = breed class."
    )
    path = os.path.join(TSNE_DIR, "tsne_efficientnet.png")
    if os.path.exists(path):
        st.image(path, use_container_width=True)
    else:
        st.warning("t-SNE plot not found.")


def show_about_page():
    st.header("ℹ️ About this Project")
    st.markdown("""
### Indian Bovine Breed Classification

This app classifies cattle/buffalo images into **14 Indian bovine breeds** using an
ensemble of deep learning models trained on the
[Indian Bovine Breeds dataset](https://www.kaggle.com/datasets/vishruthmolugu/indian-bovine-breeds).

---

#### Breeds covered
| | | | |
|---|---|---|---|
| Ayrshire | Brown Swiss | Gir | Hallikar |
| Holstein Friesian | Jersey | Kankrej | Murrah |
| Nagpuri | Ongole | Red Dane | Red Sindhi |
| Sahiwal | Tharparkar | | |

---

#### Models trained

| Model | Architecture | Val Accuracy |
|---|---|---|
| EfficientNet-B3 | CNN (timm) | 67.13% |
| DenseNet-121 | CNN (timm) | 68.33% |
| MobileNetV2 | CNN (timm) | 66.14% |
| HybridNet | CNN + HOG/LBP | 66.53% |
| **Ensemble** | Soft voting | **best overall** |

---

#### Pipeline
- **Preprocessing**: CLAHE contrast enhancement → resize 224×224 → ImageNet normalisation
- **Hand-crafted features** (HybridNet): HOG (9 orientations) + LBP (uniform, R=1, P=8)
- **Training**: AdamW + cosine LR schedule + label smoothing (0.1), 10 epochs
- **Augmentation**: random flip, rotation ±15°, resized crop, colour jitter
    """)

# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Indian Bovine Breed Classifier",
    page_icon="🐄",
    layout="wide",
)

st.title("🐄 Indian Bovine Breed Classifier")
st.caption("14-class cattle/buffalo breed identification using deep learning.")

# Sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["🔍 Predict", "📊 Training Results", "🗺️ t-SNE", "ℹ️ About"],
)

st.sidebar.divider()
st.sidebar.write("**Device:**", str(DEVICE).upper())
st.sidebar.write("**Models dir:**")
st.sidebar.code(MODELS_DIR, language=None)

# Load models once
with st.spinner("Loading models (first run takes a moment)…"):
    try:
        models = load_all_models()
        st.sidebar.success("All 4 models loaded ✅")
    except Exception as e:
        st.sidebar.error(f"Model load failed: {e}")
        models = None

# Route pages
if page == "🔍 Predict":
    if models:
        show_predict_page(models)
    else:
        st.error(
            "Models could not be loaded. Make sure the `all_outputs (1)/models/` "
            "folder contains all four `.pth` files."
        )
elif page == "📊 Training Results":
    show_results_page()
elif page == "🗺️ t-SNE":
    show_tsne_page()
elif page == "ℹ️ About":
    show_about_page()
