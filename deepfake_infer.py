# pip install -U transformers torch pillow

import torch
from PIL import Image
from transformers import AutoImageProcessor, SiglipForImageClassification

MODEL_NAME = "prithivMLmods/deepfake-detector-model-v1"  # fake vs real  [oai_citation:1‡Hugging Face](https://huggingface.co/prithivMLmods/deepfake-detector-model-v1?utm_source=chatgpt.com)
device = "cuda" if torch.cuda.is_available() else "cpu"

model = SiglipForImageClassification.from_pretrained(MODEL_NAME).to(device)
processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

id2label = {0: "fake", 1: "real"}  # as shown in the model card  [oai_citation:2‡Hugging Face](https://huggingface.co/prithivMLmods/deepfake-detector-model-v1?utm_source=chatgpt.com)

def predict_image(path: str):
    img = Image.open(path).convert("RGB")
    inputs = processor(images=img, return_tensors="pt").to(device)

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]

    pred = int(probs.argmax())
    return id2label[pred], float(probs[pred])

if __name__ == "__main__":
    import sys
    label, conf = predict_image(sys.argv[1])
    print(f"{label.upper()}  confidence={conf:.3f}")