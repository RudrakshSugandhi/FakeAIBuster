import cv2
import numpy as np
import tensorflow as tf
from transformers import pipeline
from PIL import Image

class FakeImageDetector:
    def __init__(self):
        """
        Initialize the detector using Deep-Fake-Detector-v2-Model from Hugging Face.
        """
        self.detector = pipeline("image-classification", model="aliabd/Deep-Fake-Detector-v2-Model")

    def predict(self, image_path):
        """
        Predict whether the image is fake or real using the Hugging Face model.
        :param image_path: Path to the image file.
        :return: Prediction label and confidence score.
        """
        image = Image.open(image_path)
        result = self.detector(image)
        if not result:
            print("No prediction returned.")
            return None
        top_result = max(result, key=lambda x: x['score'])
        label = top_result['label']
        confidence = top_result['score']
        print(f"Predicted label: {label}, confidence: {confidence:.2f}")
        return label, confidence

if __name__ == "__main__":
    detector = FakeImageDetector()
    label, confidence = detector.predict("image1.jpg")
    print(f"Prediction: {label} (confidence: {confidence:.2f})")