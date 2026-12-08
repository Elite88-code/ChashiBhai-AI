"""
Configuration file for Plant Disease Detector
Works on both Windows and Ubuntu
Configured for Ultralytics YOLO classification with 8 classes
"""

import os
import sys

# Detect operating system
IS_WINDOWS = sys.platform == 'win32'
IS_LINUX = sys.platform == 'linux'
IS_MAC = sys.platform == 'darwin'

print(f"Detected OS: {sys.platform}")

# Get the base directory (project root)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Model path (using os.path.join for cross-platform compatibility)
MODEL_PATH = os.path.join(BASE_DIR, "models", "best.pt")
SOIL_MODEL_PATH = os.path.join(BASE_DIR, "models", "soil_model.pt")
SOIL_TYPE_MODEL_PATH = os.path.join(BASE_DIR, "models", "soil_type_model.pt")

# Image settings for YOLO classifier
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 1
CONFIDENCE_THRESHOLD = 70.0  # Percentage (70% and above is confident)

# Camera settings
CAMERA_INDEX = 0  # Default webcam

# Disease classes and information (3 classes for MobileNetV3-Small)
DISEASES = {
    0: {
        "name": "Anthracnose",
        "advice": "Remove affected leaves, improve air circulation, and apply copper-based fungicide.",
        "bn_name": "অ্যান্থ্রাকনোসিস",
        "treatment": "Use a fungicide spray and avoid overhead irrigation.",
        "cause": "Fungal infection causing dark lesions on leaves"
    },
    1: {
        "name": "Bacterial Canker",
        "advice": "Prune infected tissue with sterilized tools and apply an appropriate bactericide.",
        "bn_name": "ব্যাক্টেরিয়াল কর্ণার",
        "treatment": "Use copper or bactericidal sprays and remove infected parts.",
        "cause": "Bacterial infection that attacks stems and leaves"
    },
    2: {
        "name": "Cutting Weevil",
        "advice": "Inspect for chewing insects and treat with neem oil or an insecticide.",
        "bn_name": "কাটিং উইভিল",
        "treatment": "Apply insecticidal soap or neem oil and remove damaged leaves.",
        "cause": "Insect damage from leaf-chewing beetles"
    },
    3: {
        "name": "Die Back",
        "advice": "Remove the dead portions, avoid overwatering, and improve root drainage.",
        "bn_name": "ডাই ব্যাক",
        "treatment": "Prune affected branches and adjust watering schedule.",
        "cause": "Stress, root rot, or fungal infection leading to leaf dieback"
    },
    4: {
        "name": "Gall Midge",
        "advice": "Remove affected shoots and apply horticultural oil if needed.",
        "bn_name": "গল মিজ",
        "treatment": "Use insect control measures and remove galled plant tissue.",
        "cause": "Insect infestation causing distorted growth"
    },
    5: {
        "name": "Healthy",
        "advice": "Plant is healthy. Continue regular care and monitoring.",
        "bn_name": "সুস্থ",
        "treatment": "No treatment needed unless symptoms appear.",
        "cause": "Plant appears healthy"
    },
    6: {
        "name": "Powdery Mildew",
        "advice": "Apply sulfur dust or neem oil spray and increase airflow around the plant.",
        "bn_name": "পাউডারি মিলডিউ",
        "treatment": "Use a fungicide and avoid high humidity.",
        "cause": "Fungal infection producing white powdery growth"
    },
    7: {
        "name": "Sooty Mould",
        "advice": "Spray leaves with water to rinse off sooty deposits and control sap-sucking insects.",
        "bn_name": "সুটি ছোপ",
        "treatment": "Remove the mold and treat underlying insect pests.",
        "cause": "Fungal growth on honeydew from aphids or scale insects"
    }
}

# Folder paths
DATA_DIR = os.path.join(BASE_DIR, "data")
TEST_IMAGES_DIR = os.path.join(DATA_DIR, "test_images")
CAPTURED_DIR = os.path.join(DATA_DIR, "captured")

OUTPUT_DIR = os.path.join(BASE_DIR, "output")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
LOGS_DIR = os.path.join(OUTPUT_DIR, "logs")

# Create directories if they don't exist
for dir_path in [TEST_IMAGES_DIR, CAPTURED_DIR, RESULTS_DIR, LOGS_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# Platform-specific settings
if IS_WINDOWS:
    TKINTER_AVAILABLE = True
else:
    TKINTER_AVAILABLE = True

# Model performance settings
USE_QUANTIZATION = True  # Enable for smaller model size
NUM_THREADS = 2  # For CPU optimization (low-end PC)
