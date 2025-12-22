import streamlit as st
import torch
from PIL import Image
from transformers import AutoImageProcessor, SiglipForImageClassification

MODEL_NAME = "prithivMLmods/deepfake-detector-model-v1"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Map model output index -> label
ID2LABEL = {0: "fake", 1: "real"}

st.set_page_config(page_title="Real vs Fake Image Detector", page_icon="🧪", layout="centered")
st.title("🧪 Real vs Fake Image Detector")
st.caption("Upload an image and the model will predict REAL vs FAKE.")

@st.cache_resource
def load_model():
    model = SiglipForImageClassification.from_pretrained(MODEL_NAME).to(DEVICE)
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    model.eval()
    return model, processor

model, processor = load_model()

def predict_pil_image(img: Image.Image):
    img = img.convert("RGB")
    inputs = processor(images=img, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()[0]

    pred_idx = int(probs.argmax())
    pred_label = ID2LABEL[pred_idx]
    confidence = float(probs[pred_idx])

    return pred_label, confidence, probs  # probs[0]=fake, probs[1]=real

uploaded = st.file_uploader("Upload an image (jpg/png/webp)", type=["jpg", "jpeg", "png", "webp"])

if uploaded:
    img = Image.open(uploaded)
    st.image(img, caption="Uploaded image", use_container_width=True)

    if st.button("Detect", type="primary"):
        with st.spinner("Running detection..."):
            label, conf, probs = predict_pil_image(img)

        st.subheader("Result")
        if label == "real":
            st.success(f"✅ REAL  (confidence: {conf:.3f})")
        else:
            st.error(f"⚠️ FAKE  (confidence: {conf:.3f})")

        st.subheader("Probabilities")
        st.write({
            "fake_prob": float(probs[0]),
            "real_prob": float(probs[1]),
        })

        st.progress(min(max(conf, 0.0), 1.0))
else:
    st.info("Upload an image to begin.")