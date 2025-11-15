"""
FakeAIBuster: Streamlit web application for detecting AI-generated images.
Combines multiple detection methods for robust fake image detection.
"""
import streamlit as st
from PIL import Image
import os
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from myapp.detectors.xception import XceptionDetector
from myapp.detectors.freqnet import FreqNetDetector
from myapp.detectors.prnu_detector import PRNUDetector


def main():
    """Main Streamlit application."""
    st.set_page_config(page_title="FakeAIBuster", layout="wide")
    st.title("🔍 FakeAIBuster: AI-Generated Image Detector")
    st.markdown("Detect fake and AI-generated images using multiple advanced detection methods.")

    # Sidebar for method selection
    st.sidebar.title("Detection Methods")
    methods = st.sidebar.multiselect(
        "Select detection methods:",
        ["Xception CNN", "Frequency Domain", "PRNU Detector"],
        default=["Xception CNN"]
    )

    # Main content area
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp"])

    if uploaded_file is not None:
        # Save uploaded file temporarily
        temp_image_path = "temp_image.jpg"
        with open(temp_image_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        # Display uploaded image
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Uploaded Image")
            image = Image.open(uploaded_file)
            st.image(image, use_column_width=True)

        with col2:
            st.subheader("Detection Results")
            results = {}

            # Run selected detectors
            if "Xception CNN" in methods:
                with st.spinner("Running Xception CNN..."):
                    xception = XceptionDetector()
                    results["Xception"] = xception.predict(temp_image_path)

            if "Frequency Domain" in methods:
                with st.spinner("Running Frequency Domain Analysis..."):
                    freqnet = FreqNetDetector()
                    results["FreqNet"] = freqnet.predict(temp_image_path)

            if "PRNU Detector" in methods:
                with st.spinner("Running PRNU Camera Noise Analysis..."):
                    prnu = PRNUDetector()
                    results["PRNU"] = prnu.predict(temp_image_path)

            # Display results
            for method_name, result in results.items():
                st.markdown(f"### {method_name}")
                if "error" in result:
                    st.error(f"Error: {result['error']}")
                else:
                    label = result.get("label", "UNKNOWN")
                    confidence = result.get("confidence", 0.0)
                    color = "🔴" if label == "FAKE" else "🟢"
                    st.markdown(f"{color} **{label}** (Confidence: {confidence:.2%})")

                    if "details" in result:
                        with st.expander("View Details"):
                            st.json(result["details"])

            # Summary
            st.markdown("---")
            st.subheader("Summary")
            fake_count = sum(1 for r in results.values() if r.get("label") == "FAKE" and "error" not in r)
            total_methods = len([r for r in results.values() if "error" not in r])

            if total_methods > 0:
                if fake_count >= total_methods / 2:
                    st.warning(f"⚠️ Image may be **FAKE** ({fake_count}/{total_methods} detectors flagged it)")
                else:
                    st.success(f"✓ Image appears **REAL** ({total_methods - fake_count}/{total_methods} detectors confirmed)")
            else:
                st.info("No successful detections")

        # Cleanup
        if os.path.exists(temp_image_path):
            os.remove(temp_image_path)

    st.markdown("---")
    st.markdown("### About FakeAIBuster")
    st.info(
        """
        FakeAIBuster uses three complementary detection methods:
        
        1. **Xception CNN**: Deep learning-based detector trained on fake image datasets.
        2. **Frequency Domain Analysis**: Detects anomalies in FFT and DCT coefficients.
        3. **PRNU Detector**: Identifies missing camera sensor fingerprints in AI-generated images.
        
        For best results, use multiple methods together!
        """
    )


if __name__ == "__main__":
    main()
