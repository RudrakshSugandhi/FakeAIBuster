"""
Frequency domain detection for fake images.
Analyzes Fourier transform and DCT coefficients to detect AI-generated patterns.
"""
import numpy as np
import cv2
from scipy import fftpack


class FreqNetDetector:
    def __init__(self):
        """Initialize FreqNetDetector."""
        self.name = "Frequency Domain Detector"

    def analyze_frequency_domain(self, image_path):
        """
        Analyze frequency domain characteristics of image.
        :param image_path: Path to the image file.
        :return: Dictionary with frequency analysis results.
        """
        try:
            image = cv2.imread(image_path)
            if image is None:
                return {"error": f"Could not load image: {image_path}"}
            
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Compute FFT
            fft = np.fft.fft2(gray)
            fft_shift = np.fft.fftshift(fft)
            magnitude_spectrum = np.abs(fft_shift)
            
            # Compute DCT
            dct = fftpack.dct(fftpack.dct(gray.astype(float), axis=0), axis=1)
            
            # Extract features
            fft_mean = np.mean(magnitude_spectrum)
            fft_std = np.std(magnitude_spectrum)
            dct_energy = np.sum(dct ** 2)
            
            # Simple heuristic: AI-generated images often have different frequency signatures
            confidence = min(abs(fft_std / (fft_mean + 1e-6)) / 2, 1.0)
            
            return {
                "fft_mean": float(fft_mean),
                "fft_std": float(fft_std),
                "dct_energy": float(dct_energy),
                "confidence": float(confidence),
                "method": self.name
            }
        except Exception as e:
            return {"error": f"Frequency analysis failed: {str(e)}"}

    def predict(self, image_path):
        """
        Predict if image is fake based on frequency analysis.
        :param image_path: Path to the image file.
        :return: Prediction result.
        """
        analysis = self.analyze_frequency_domain(image_path)
        
        if "error" in analysis:
            return analysis
        
        confidence = analysis.get("confidence", 0.5)
        label = "FAKE" if confidence > 0.5 else "REAL"
        
        return {
            "label": label,
            "confidence": confidence,
            "method": self.name,
            "details": analysis
        }
