"""
Xception-based CNN detector for fake image detection.
Uses transfer learning from pre-trained Xception model.
"""
import numpy as np
from transformers import pipeline
from myapp.utils.preprocess import preprocess_for_model


class XceptionDetector:
    def __init__(self):
        """Initialize XceptionDetector using Hugging Face model."""
        try:
            self.detector = pipeline("image-classification", model="aliabd/Deep-Fake-Detector-v2-Model")
            self.name = "Xception CNN Detector"
        except Exception as e:
            print(f"Error loading Xception detector: {e}")
            self.detector = None

    def predict(self, image_path):
        """
        Predict if image is fake or real using Xception model.
        :param image_path: Path to the image file.
        :return: Prediction result with label and confidence.
        """
        if self.detector is None:
            return {"error": "Model not loaded"}

        try:
            from PIL import Image
            image = Image.open(image_path)
            result = self.detector(image)
            
            if not result:
                return {"error": "No prediction returned"}
            
            top_result = max(result, key=lambda x: x['score'])
            return {
                "label": top_result['label'],
                "confidence": float(top_result['score']),
                "method": self.name
            }
        except Exception as e:
            return {"error": f"Prediction failed: {str(e)}"}
