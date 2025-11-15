import cv2
import numpy as np
from PIL import Image


def load_image(image_path):
    """
    Load an image from file path.
    :param image_path: Path to the image file.
    :return: Image as numpy array (BGR format).
    """
    try:
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        return image
    except Exception as e:
        print(f"Error loading image: {e}")
        return None


def resize_image(image, size=(224, 224)):
    """
    Resize image to specified size.
    :param image: Input image (numpy array).
    :param size: Target size as tuple (height, width).
    :return: Resized image.
    """
    try:
        resized = cv2.resize(image, (size[1], size[0]))
        return resized
    except Exception as e:
        print(f"Error resizing image: {e}")
        return None


def normalize_image(image):
    """
    Normalize image pixel values to [0, 1].
    :param image: Input image (numpy array).
    :return: Normalized image.
    """
    return image.astype(np.float32) / 255.0


def convert_bgr_to_rgb(image):
    """
    Convert image from BGR (OpenCV) to RGB format.
    :param image: Input image (BGR format).
    :return: Image in RGB format.
    """
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def preprocess_for_model(image_path, size=(224, 224)):
    """
    Complete preprocessing pipeline for deep learning models.
    :param image_path: Path to the image file.
    :param size: Target size for the image.
    :return: Preprocessed image ready for model inference.
    """
    image = load_image(image_path)
    if image is None:
        return None
    
    image = resize_image(image, size)
    if image is None:
        return None
    
    image = convert_bgr_to_rgb(image)
    image = normalize_image(image)
    
    return np.expand_dims(image, axis=0)  # Add batch dimension
