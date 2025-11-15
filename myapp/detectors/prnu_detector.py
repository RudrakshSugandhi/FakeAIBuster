"""
PRNU (Photo Response Non-Uniformity) detector for detecting camera artifacts.
Identifies inconsistencies in camera sensor patterns to detect fake images.
"""
import numpy as np
import cv2


class PRNUDetector:
    def __init__(self):
        """Initialize PRNU detector."""
        self.name = "PRNU Camera Noise Detector"

    def extract_noise_residual(self, image_path):
        """
        Extract noise residual from image using Wiener filter.
        :param image_path: Path to the image file.
        :return: Noise residual pattern.
        """
        try:
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if image is None:
                return None
            
            image = image.astype(np.float32) / 255.0
            
            # Apply high-pass filter to extract noise
            kernel = np.array([[-1, -1, -1],
                               [-1,  8, -1],
                               [-1, -1, -1]], dtype=np.float32) / 8.0
            noise = cv2.filter2D(image, -1, kernel)
            
            return noise
        except Exception as e:
            print(f"Error extracting noise: {e}")
            return None

    def compute_prnu_signature(self, image_path):
        """
        Compute PRNU signature of the image.
        :param image_path: Path to the image file.
        :return: PRNU metrics.
        """
        try:
            image = cv2.imread(image_path)
            if image is None:
                return {"error": f"Could not load image: {image_path}"}
            
            # Extract noise from each channel
            noise_residuals = []
            for channel in cv2.split(image):
                channel = channel.astype(np.float32) / 255.0
                kernel = np.array([[-1, -1, -1],
                                   [-1,  8, -1],
                                   [-1, -1, -1]], dtype=np.float32) / 8.0
                noise = cv2.filter2D(channel, -1, kernel)
                noise_residuals.append(noise)
            
            # Compute statistics
            all_noise = np.concatenate([n.flatten() for n in noise_residuals])
            noise_variance = np.var(all_noise)
            noise_entropy = -np.sum(np.histogram(all_noise, bins=256, range=(0, 1))[0] * 
                                    np.log2(np.histogram(all_noise, bins=256, range=(0, 1))[0] + 1e-10))
            
            return {
                "noise_variance": float(noise_variance),
                "noise_entropy": float(noise_entropy),
                "method": self.name
            }
        except Exception as e:
            return {"error": f"PRNU analysis failed: {str(e)}"}

    def predict(self, image_path):
        """
        Predict if image is fake based on PRNU analysis.
        :param image_path: Path to the image file.
        :return: Prediction result.
        """
        prnu_metrics = self.compute_prnu_signature(image_path)
        
        if "error" in prnu_metrics:
            return prnu_metrics
        
        # Heuristic: AI-generated images often have different noise patterns
        noise_variance = prnu_metrics.get("noise_variance", 0)
        confidence = min(abs(noise_variance) * 2, 1.0)
        label = "FAKE" if confidence > 0.5 else "REAL"
        
        return {
            "label": label,
            "confidence": confidence,
            "method": self.name,
            "details": prnu_metrics
        }
