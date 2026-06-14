import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import json
import re
import os
from transformers import AutoTokenizer, AutoModel

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Arabic Review Analyzer",
    page_icon="🔍",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans+Arabic:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans Arabic', sans-serif;
}

.stApp {
    background: #0a0a0f;
    color: #e8e6e0;
}

/* Header */
.main-header {
    text-align: center;
    padding: 2.5rem 0 1.5rem;
}
.main-header h1 {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.6rem;
    font-weight: 600;
    color: #e8e6e0;
    letter-spacing: -0.02em;
    margin: 0;
}
.main-header .subtitle {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    color: #5a5a6e;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-top: 0.4rem;
}
.accent-line {
    width: 40px;
    height: 2px;
    background: #7c6af7;
    margin: 1rem auto 0;
}

/* Text area */
.stTextArea textarea {
    background: #12121a !important;
    border: 1px solid #1e1e2e !important;
    border-radius: 8px !important;
    color: #e8e6e0 !important;
    font-family: 'IBM Plex Sans Arabic', sans-serif !important;
    font-size: 1rem !important;
    line-height: 1.7 !important;
    direction: rtl;
    padding: 1rem !important;
    transition: border-color 0.2s;
}
.stTextArea textarea:focus {
    border-color: #7c6af7 !important;
    box-shadow: 0 0 0 1px #7c6af722 !important;
}

/* Button */
.stButton > button {
    background: #7c6af7 !important;
    color: #fff !important;
    border: none !important;
    border-radius: 6px !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.8rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.06em !important;
    padding: 0.65rem 2rem !important;
    width: 100% !important;
    transition: all 0.15s !important;
}
.stButton > button:hover {
    background: #6b59e6 !important;
    transform: translateY(-1px);
}

/* Result cards */
.result-container {
    margin-top: 2rem;
}
.aspect-card {
    background: #12121a;
    border: 1px solid #1e1e2e;
    border-radius: 10px;
    padding: 1.1rem 1.4rem;
    margin-bottom: 0.75rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    transition: border-color 0.2s;
}
.aspect-card:hover {
    border-color: #2a2a3e;
}
.aspect-name {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.85rem;
    color: #9896b0;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}
.sentiment-badge {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.75rem;
    font-weight: 600;
    padding: 0.25rem 0.75rem;
    border-radius: 20px;
    letter-spacing: 0.05em;
}
.sentiment-positive {
    background: #0d2a1a;
    color: #3ddc84;
    border: 1px solid #1a4a2e;
}
.sentiment-negative {
    background: #2a0d0d;
    color: #ff6b6b;
    border: 1px solid #4a1a1a;
}
.sentiment-neutral {
    background: #1a1a2a;
    color: #8888cc;
    border: 1px solid #2a2a4a;
}
.confidence-bar {
    height: 3px;
    background: #1e1e2e;
    border-radius: 2px;
    margin-top: 0.5rem;
    overflow: hidden;
}
.confidence-fill {
    height: 100%;
    border-radius: 2px;
    transition: width 0.6s ease;
}

/* Stats row */
.stats-row {
    display: flex;
    gap: 0.75rem;
    margin-bottom: 1.5rem;
}
.stat-box {
    flex: 1;
    background: #12121a;
    border: 1px solid #1e1e2e;
    border-radius: 8px;
    padding: 0.9rem;
    text-align: center;
}
.stat-value {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.6rem;
    font-weight: 600;
    color: #7c6af7;
    line-height: 1;
}
.stat-label {
    font-size: 0.68rem;
    color: #5a5a6e;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-top: 0.3rem;
}

/* Section label */
.section-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    color: #5a5a6e;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    margin-bottom: 0.75rem;
}

/* Example pills */
.example-pill {
    display: inline-block;
    background: #12121a;
    border: 1px solid #1e1e2e;
    border-radius: 20px;
    padding: 0.3rem 0.9rem;
    font-size: 0.8rem;
    color: #9896b0;
    cursor: pointer;
    margin: 0.2rem;
    transition: all 0.15s;
    direction: rtl;
}

/* Divider */
.custom-divider {
    border: none;
    border-top: 1px solid #1e1e2e;
    margin: 2rem 0;
}

/* None result */
.none-result {
    background: #12121a;
    border: 1px solid #1e1e2e;
    border-radius: 10px;
    padding: 2rem;
    text-align: center;
    color: #5a5a6e;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.85rem;
}

/* Hide streamlit elements */
#MainMenu, footer, header {visibility: hidden;}
.block-container {padding-top: 0 !important; max-width: 720px;}
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────
MODEL_NAME = "aubmindlab/bert-base-arabertv02"
MAX_LEN    = 192
ASPECTS    = ["food","service","price","cleanliness","delivery",
              "ambiance","app_experience","general","none"]
SENTIMENTS = ["positive","negative","neutral"]
SAVE_DIR   = "saved_models"

A2I = {a:i for i,a in enumerate(ASPECTS)}
I2A = {i:a for a,i in A2I.items()}
S2I = {s:i for i,s in enumerate(SENTIMENTS)}
I2S = {i:s for s,i in S2I.items()}

ASPECT_ICONS = {
    "food": "🍽️", "service": "👤", "price": "💰",
    "cleanliness": "✨", "delivery": "🚚", "ambiance": "🏮",
    "app_experience": "📱", "general": "💬", "none": "—"
}

ASPECT_LABELS = {
    "food": "Food Quality", "service": "Service",
    "price": "Price / Value", "cleanliness": "Cleanliness",
    "delivery": "Delivery", "ambiance": "Ambiance",
    "app_experience": "App Experience", "general": "General",
    "none": "No Aspect"
}

EXAMPLE_REVIEWS = [
    "الأكل كان لذيذ جداً بس الخدمة كانت بطيئة شوية والأسعار مناسبة",
    "مطعم رائع والجو حلو بس التوصيل اتأخر كتير",
    "التطبيق بيتعطل دايماً والدعم الفني مش بيرد",
    "نظافة المكان ممتازة والموظفين محترمين جداً",
    "أسوأ تجربة في حياتي الأكل بارد والخدمة وقحة",
]

# ── Model loading ─────────────────────────────────────────────
class BERTClassifier(nn.Module):
    def __init__(self, model_name, num_labels, dropout=0.2, freeze_layers=3):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Linear(self.bert.config.hidden_size, num_labels)

    def forward(self, input_ids, attention_mask):
        h = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return self.fc(self.drop(h.last_hidden_state[:, 0]))


def normalize(text):
    if not isinstance(text, str): return ""
    text = text.lower()
    text = re.sub(r'http\S+|@\S+|#\S+', ' ', text)
    text = re.sub('[إأآا]', 'ا', text)
    text = re.sub('[ؤئ]', 'ء', text)
    text = re.sub('ى', 'ي', text)
    text = re.sub('[\u064b-\u065f\u0640]', '', text)
    text = re.sub(r'(.)\1{2,}', r'\1\1', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


@st.cache_resource(show_spinner=False)
def load_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok    = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Load thresholds
    thr_path = "aspect_thresholds.json"
    if os.path.exists(thr_path):
        with open(thr_path) as f:
            thresholds = json.load(f)
    else:
        thresholds = {a: 0.5 for a in ASPECTS}

    # Aspect model — try finetuned first, then base
    asp_model = BERTClassifier(MODEL_NAME, len(ASPECTS)).to(device)
    for pt in ["saved_models/aspect_model_finetuned.pt", "saved_models/aspect_model.pt"]:
        if os.path.exists(pt):
            asp_model.load_state_dict(torch.load(pt, map_location=device, weights_only=False))
            break
    asp_model.eval()

    # Sentiment model — try rated first, then base
    sent_model = BERTClassifier(MODEL_NAME, len(SENTIMENTS)).to(device)
    for pt in ["saved_models/sent_model_rated.pt", "saved_models/sentiment_model.pt"]:
        if os.path.exists(pt):
            sent_model.load_state_dict(torch.load(pt, map_location=device, weights_only=False))
            break
    sent_model.eval()

    return tok, asp_model, sent_model, thresholds, device


def predict(text, tok, asp_model, sent_model, thresholds, device, star_rating=3):
    clean = normalize(text)

    enc = tok(clean, max_length=MAX_LEN, padding="max_length",
              truncation=True, return_tensors="pt")
    input_ids      = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    # Aspect inference
    with torch.no_grad():
        asp_logits = asp_model(input_ids, attention_mask)
        asp_probs  = torch.sigmoid(asp_logits).cpu().numpy()[0]

    aspects = [
        a for i, a in enumerate(ASPECTS)
        if a != "none" and asp_probs[i] >= thresholds.get(a, 0.5)
    ]
    if not aspects:
        aspects = ["none"]

    # Sentiment inference
    def rating_prior(stars):
        if stars <= 2: return "negative"
        if stars >= 4: return "positive"
        return None

    prior = rating_prior(star_rating)
    results = []

    for asp in aspects:
        if asp == "none":
            results.append({
                "aspect": asp, "sentiment": "neutral",
                "confidence": 1.0, "asp_prob": float(asp_probs[A2I[asp]])
            })
            continue

        combined = f"[RATING_{star_rating}] {clean} [SEP] {asp}"
        enc2 = tok(combined, max_length=MAX_LEN, padding="max_length",
                   truncation=True, return_tensors="pt")

        with torch.no_grad():
            logits = sent_model(enc2["input_ids"].to(device),
                                enc2["attention_mask"].to(device))
            probs  = torch.softmax(logits, dim=1)[0].cpu().numpy()

        pred_idx   = probs.argmax()
        confidence = float(probs[pred_idx])
        sentiment  = SENTIMENTS[pred_idx]

        if confidence < 0.45 and prior is not None:
            sentiment  = prior
            confidence = 0.45

        results.append({
            "aspect": asp,
            "sentiment": sentiment,
            "confidence": confidence,
            "asp_prob": float(asp_probs[A2I[asp]])
        })

    return results, asp_probs


# ── UI ────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>Arabic Review Analyzer</h1>
    <div class="subtitle">Aspect-Based Sentiment Analysis · AraBERT</div>
    <div class="accent-line"></div>
</div>
""", unsafe_allow_html=True)

# Load models
with st.spinner("Loading models..."):
    try:
        tok, asp_model, sent_model, thresholds, device = load_models()
        model_loaded = True
    except Exception as e:
        st.error(f"Could not load models: {e}")
        model_loaded = False

if model_loaded:
    device_name = "GPU ✓" if torch.cuda.is_available() else "CPU"
    st.markdown(f"""
    <div class="stats-row">
        <div class="stat-box">
            <div class="stat-value">76.8%</div>
            <div class="stat-label">F1 Score</div>
        </div>
        <div class="stat-box">
            <div class="stat-value">9</div>
            <div class="stat-label">Aspect Classes</div>
        </div>
        <div class="stat-box">
            <div class="stat-value">3</div>
            <div class="stat-label">Sentiment Classes</div>
        </div>
        <div class="stat-box">
            <div class="stat-value">{device_name}</div>
            <div class="stat-label">Device</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Examples
    st.markdown('<div class="section-label">Try an example</div>', unsafe_allow_html=True)
    cols = st.columns(len(EXAMPLE_REVIEWS))
    selected_example = None
    for i, (col, ex) in enumerate(zip(cols, EXAMPLE_REVIEWS)):
        with col:
            if st.button(f"#{i+1}", key=f"ex_{i}", use_container_width=True):
                selected_example = ex

    # Input
    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
    default_text = selected_example if selected_example else ""
    review_text = st.text_area(
        "Review text",
        value=default_text,
        height=130,
        placeholder="اكتب التقييم هنا... (Write your Arabic review here)",
        label_visibility="collapsed"
    )

    col1, col2 = st.columns([2, 1])
    with col1:
        star_rating = st.select_slider(
            "Star rating",
            options=[1, 2, 3, 4, 5],
            value=3,
            format_func=lambda x: "⭐" * x
        )
    with col2:
        analyze = st.button("ANALYZE →", use_container_width=True)

    # Results
    if analyze and review_text.strip():
        with st.spinner(""):
            results, asp_probs = predict(
                review_text, tok, asp_model, sent_model,
                thresholds, device, star_rating
            )

        st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
        st.markdown('<div class="section-label">Detected Aspects & Sentiments</div>', unsafe_allow_html=True)

        if results[0]["aspect"] == "none":
            st.markdown('<div class="none-result">No specific aspects detected in this review.</div>',
                       unsafe_allow_html=True)
        else:
            for r in results:
                asp      = r["aspect"]
                sent     = r["sentiment"]
                conf     = r["confidence"]
                icon     = ASPECT_ICONS.get(asp, "")
                label    = ASPECT_LABELS.get(asp, asp)
                badge_cls = f"sentiment-{sent}"

                conf_color = {
                    "positive": "#3ddc84",
                    "negative": "#ff6b6b",
                    "neutral":  "#8888cc"
                }.get(sent, "#7c6af7")

                st.markdown(f"""
                <div class="aspect-card">
                    <div>
                        <div class="aspect-name">{icon} {label}</div>
                        <div class="confidence-bar">
                            <div class="confidence-fill" style="width:{conf*100:.0f}%;background:{conf_color}"></div>
                        </div>
                    </div>
                    <div>
                        <span class="sentiment-badge {badge_cls}">{sent.upper()}</span>
                        <div style="font-family:'IBM Plex Mono',monospace;font-size:0.65rem;color:#5a5a6e;text-align:right;margin-top:0.3rem">{conf*100:.0f}% conf</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        # Aspect probability breakdown
        with st.expander("Raw aspect probabilities"):
            prob_data = {
                ASPECT_LABELS.get(a, a): [float(asp_probs[i]), thresholds.get(a, 0.5)]
                for i, a in enumerate(ASPECTS) if a != "none"
            }
            df_probs = pd.DataFrame(prob_data, index=["Probability", "Threshold"]).T
            df_probs["Detected"] = df_probs["Probability"] >= df_probs["Threshold"]
            st.dataframe(
                df_probs.style.format({"Probability": "{:.3f}", "Threshold": "{:.2f}"}),
                use_container_width=True
            )

    elif analyze and not review_text.strip():
        st.warning("Please enter a review to analyze.")