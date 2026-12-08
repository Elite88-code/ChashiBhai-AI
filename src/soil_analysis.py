"""
Soil analysis backend for soil moisture and soil type classification.
Uses Ultralytics YOLO classification models for soil condition inference.
"""

import os
import cv2
from ultralytics import YOLO
from src.config import SOIL_MODEL_PATH, SOIL_TYPE_MODEL_PATH

MOISTURE_LABELS = {
    "dry": "Dry",
    "moderate": "Moderate",
    "wet": "Wet",
}

SOIL_TYPE_LABELS = {
    "alluvial": "Alluvial Soil",
    "black": "Black Soil",
    "clay": "Clay Soil",
    "red": "Red Soil",
}

MOISTURE_RECOMMENDATIONS = {
    "Dry": "Soil is dry. Irrigate soon and use mulch to retain moisture. Avoid overwatering next time by checking topsoil before irrigation.",
    "Moderate": "Soil moisture is balanced. Maintain regular watering and monitor after heavy sun or rain.",
    "Wet": "Soil is wet. Improve drainage and avoid additional watering to prevent root rot.",
}

SOIL_TYPE_RECOMMENDATIONS = {
    "Alluvial Soil": "Rich and fertile alluvial soil. Great for rice, vegetables, and leafy crops. Maintain organic content for best results.",
    "Black Soil": "Black soil holds moisture well. Use it for cotton, pulses, and sugarcane, but ensure good aeration for seedlings.",
    "Clay Soil": "Clay soil drains slowly and can compact. Add compost and organic matter to improve texture and root growth.",
    "Red Soil": "Red soil drains quickly. Add organic matter and mulch to retain moisture and nutrients.",
}

SOIL_TYPE_EXPLANATIONS = {
    "Alluvial Soil": "Alluvial soil is fertile and rich in minerals brought by rivers. It is suitable for high-yield crops.",
    "Black Soil": "Black soil retains moisture and is rich in organic matter. It can be heavy, so loosen it before planting.",
    "Clay Soil": "Clay soil is dense and may stay wet for longer. Mix in sand or compost to improve texture and drainage.",
    "Red Soil": "Red soil is well-draining and often low in organic matter. Use organic fertilizers and mulch to boost fertility.",
}

class SoilAnalyzer:
    """Soil analysis engine for soil photos."""

    def __init__(self, moisture_model_path=None, soil_type_model_path=None):
        self.moisture_model_path = moisture_model_path or SOIL_MODEL_PATH
        self.soil_type_model_path = soil_type_model_path or SOIL_TYPE_MODEL_PATH
        self.moisture_model = None
        self.soil_type_model = None
        self.is_loaded = False

    def load_models(self):
        """Load both soil classification models."""
        self.moisture_model = self._load_yolo_model(self.moisture_model_path)
        self.soil_type_model = self._load_yolo_model(self.soil_type_model_path)
        self.is_loaded = self.moisture_model is not None and self.soil_type_model is not None
        return self.is_loaded

    def _load_yolo_model(self, model_path):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Soil model not found: {model_path}")

        try:
            return YOLO(model_path)
        except Exception as exc:
            raise RuntimeError(f"Unable to load soil model from {model_path}: {exc}")

    def preprocess_image(self, image):
        if image is None:
            raise ValueError("No image provided for soil analysis.")

        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        image = cv2.resize(image, (224, 224))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image

    def predict_label(self, image, model):
        if model is None:
            raise RuntimeError("Soil classification model is not loaded.")

        results = model(image, verbose=False)
        if not results or not hasattr(results[0], "probs") or results[0].probs is None:
            raise RuntimeError("Soil model returned no prediction.")

        class_id = int(results[0].probs.top1)
        confidence = float(results[0].probs.top1conf.item() * 100)
        label = model.names.get(class_id, str(class_id)).lower().strip()
        return label, confidence

    def analyze_soil(self, image):
        """Return soil moisture, soil type, and a summarized recommendation report."""
        if not self.is_loaded:
            raise RuntimeError("Soil models are not loaded.")

        rgb = self.preprocess_image(image)
        moisture_raw, moisture_conf = self.predict_label(rgb, self.moisture_model)
        soil_type_raw, soil_type_conf = self.predict_label(rgb, self.soil_type_model)

        moisture_label = MOISTURE_LABELS.get(moisture_raw, moisture_raw.capitalize())
        soil_type_label = SOIL_TYPE_LABELS.get(soil_type_raw, soil_type_raw.replace('_', ' ').title())

        moisture_text = MOISTURE_RECOMMENDATIONS.get(moisture_label, "Maintain regular soil monitoring and irrigation.")
        soil_type_text = SOIL_TYPE_RECOMMENDATIONS.get(soil_type_label, "Use good soil management practices for this soil type.")
        soil_explanation = SOIL_TYPE_EXPLANATIONS.get(soil_type_label, "This soil type needs standard crop care and monitoring.")

        details = {
            "moisture_label": moisture_label,
            "moisture_confidence": round(moisture_conf, 1),
            "soil_type_label": soil_type_label,
            "soil_type_confidence": round(soil_type_conf, 1),
            "summary": f"Detected {soil_type_label} with {moisture_label} moisture.",
            "soil_condition": f"{soil_type_label} with {moisture_label} moisture",
            "recommendations": [
                moisture_text,
                soil_type_text,
                "Use balanced fertilizer, maintain good drainage, and check soil moisture before the next irrigation."
            ],
            "advice": f"{soil_explanation} {moisture_text}",
            "details": {
                "Moisture": moisture_label,
                "Moisture Confidence": f"{round(moisture_conf, 1)}%",
                "Soil Type": soil_type_label,
                "Soil Type Confidence": f"{round(soil_type_conf, 1)}%",
            }
        }

        return details
