# Notes

## Thought Process

### November 15, 2025

- Decided to focus on detecting fake AI-generated images first before extending the functionality to videos.
- The current Python module (`fake_image_detector.py`) is designed to load a pre-trained model, preprocess images, and classify them as "Fake" or "Real."
- Considering reversing or adapting pre-trained models for fake image detection by fine-tuning them on a dataset of real and fake images.
- Potential approaches:
  - Fine-tuning a pre-trained model like MobileNet or ResNet.
  - Using adversarial training (e.g., GANs) to improve fake image detection.

### Next Steps

- Collect a dataset of real and fake images for training and validation.
- Explore pre-trained models suitable for transfer learning.
- Implement a training pipeline for fine-tuning the model.
- Document the process and results for future reference.

---

This document will be updated regularly to track the development and thought process for the FakeAIBuster project.
