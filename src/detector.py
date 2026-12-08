"""
Plant disease detection using Ultralytics YOLO classification model.
"""

import os
import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO
from src.config import MODEL_PATH, DISEASES, CONFIDENCE_THRESHOLD
from src.utils import log_message

class PlantDetector:
    """
    Plant disease detector using an Ultralytics YOLO classification model.
    """

    def __init__(self, model_path=MODEL_PATH, confidence_threshold=CONFIDENCE_THRESHOLD):
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.model_names = {}
        self.is_loaded = False
        self.load_time = None
        self.predict_time = None
        self.load_model()

    def load_model(self):
        """
        Load the Ultralytics YOLO classifier model.

        Returns:
            bool: True if loaded successfully, False otherwise
        """
        start_time = time.time()

        if not os.path.exists(self.model_path):
            log_message(f"Model not found at: {self.model_path}", "ERROR")
            print(f"\n❌ Model not found at: {self.model_path}")
            print("Please place your YOLO classification model file in the 'models' folder")
            return False

        try:
            print(f"\n📂 Loading YOLO classification model...")
            log_message(f"Loading YOLO model from: {self.model_path}")
            self.model = YOLO(self.model_path)
            self.model_names = self.model.names or {}
            self.load_time = time.time() - start_time
            self.is_loaded = True

            print("✅ Model loaded successfully!")
            print(f"   📦 Path: {self.model_path}")
            print(f"   ⏱️  Load time: {self.load_time:.2f}s")
            print(f"   🎯 Classes: {len(self.model_names)}")
            return True
        except Exception as e:
            log_message(f"Error loading YOLO model: {e}", "ERROR")
            print(f"❌ Error loading model: {e}")
            self.is_loaded = False
            return False

    def get_class_name(self, class_id):
        return self.model_names.get(class_id, DISEASES.get(class_id, {}).get("name", f"Class {class_id}"))

    def get_disease_info(self, class_id):
        disease_info = DISEASES.get(class_id)
        if disease_info is not None:
            return disease_info
        return {
            "name": self.get_class_name(class_id),
            "advice": "Inspect the leaf closely and apply crop-specific treatment.",
            "bn_name": "অজানা রোগ",
            "treatment": "Consult a local agriculture expert.",
            "cause": "Unable to determine"
        }

    def predict(self, image):
        """
        Predict disease from image using YOLO classifier.

        Args:
            image: Input image (numpy array in BGR format)

        Returns:
            tuple: (class_id, confidence_percentage)
            Returns (None, 0) if prediction fails
        """
        if not self.is_loaded:
            log_message("Model not loaded. Cannot predict.", "ERROR")
            return None, 0.0

        start_time = time.time()

        try:
            results = self.model(image, verbose=False)
            if len(results) == 0:
                raise ValueError("No prediction returned from model.")

            result = results[0]
            if not hasattr(result, "probs") or result.probs is None:
                raise ValueError("Classification probabilities are missing from the model output.")

            class_id = int(result.probs.top1)
            confidence = float(result.probs.top1conf.item() * 100)
            self.predict_time = time.time() - start_time

            log_message(
                f"YOLO Prediction: Class={class_id}, Name={self.get_class_name(class_id)}, "
                f"Confidence={confidence:.1f}%, Time={self.predict_time:.3f}s"
            )
            return class_id, confidence
        except Exception as e:
            log_message(f"Prediction error: {e}", "ERROR")
            print(f"❌ Prediction error: {e}")
            return None, 0.0

    def get_gradcam_heatmap(self, image, class_id=None, overlay_alpha=0.5):
        """Produce a Grad-CAM heatmap overlay for the last classification decision."""
        if not self.is_loaded or image is None:
            return None

        try:
            model = self.model.model
            model.eval()
            features = None
            gradients = None

            def forward_hook(module, inp, out):
                nonlocal features
                features = out

            def backward_hook(module, grad_in, grad_out):
                nonlocal gradients
                gradients = grad_out[0]

            target_layer = model.model[-1].conv
            forward_handle = target_layer.register_forward_hook(forward_hook)
            backward_handle = target_layer.register_full_backward_hook(backward_hook)

            orig_h, orig_w = image.shape[:2]
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            normalized = cv2.resize(rgb, (640, 640))
            tensor = torch.from_numpy(normalized).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
            device = next(model.parameters()).device
            tensor = tensor.to(device)
            tensor.requires_grad_(True)

            results = model(tensor)
            if not isinstance(results, tuple) or len(results) < 2:
                return None

            _, logits = results
            if class_id is None:
                class_id = int(torch.argmax(logits, dim=1)[0])

            score = logits[0, class_id]
            model.zero_grad()
            score.backward(retain_graph=False)

            if features is None or gradients is None:
                return None

            weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
            cam = F.relu(torch.sum(weights * features, dim=1, keepdim=True))
            cam = F.interpolate(cam, size=(640, 640), mode='bilinear', align_corners=False)
            cam = cam[0, 0].detach().cpu().numpy()
            cam = np.maximum(cam, 0)
            if cam.max() > 0:
                cam = cam / cam.max()
            cam = cv2.resize(cam, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            cam_uint8 = np.uint8(cam * 255)

            # Highlight the leaf area in yellow and diseased focus in red.
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            lower_leaf = np.array([20, 40, 40])
            upper_leaf = np.array([95, 255, 255])
            leaf_mask = cv2.inRange(hsv, lower_leaf, upper_leaf).astype(bool)

            yellow_overlay = np.full_like(rgb, (0, 255, 255))
            base = rgb.copy()
            base[leaf_mask] = cv2.addWeighted(rgb, 0.2, yellow_overlay, 0.8, 0)[leaf_mask]

            red_heat = np.zeros_like(rgb)
            red_heat[..., 2] = cam_uint8
            final = cv2.addWeighted(base, 1.0, red_heat, 0.65, 0)

            contour_mask = (cam_uint8 > 70).astype(np.uint8) * 255
            contours, _ = cv2.findContours(contour_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(final, contours, -1, (0, 0, 255), 2)

            final = cv2.cvtColor(final, cv2.COLOR_RGB2BGR)
            return final
        except Exception as e:
            log_message(f"Grad-CAM generation error: {e}", "ERROR")
            return None
        finally:
            try:
                forward_handle.remove()
            except Exception:
                pass
            try:
                backward_handle.remove()
            except Exception:
                pass

    def predict_batch(self, images):
        results = []
        for image in images:
            results.append(self.predict(image))
        return results

    def is_ready(self):
        return self.is_loaded

    def get_model_info(self):
        if not self.is_loaded:
            return {"loaded": False}

        return {
            "loaded": True,
            "model_type": "YOLO classifier",
            "model_path": self.model_path,
            "num_classes": len(self.model_names),
            "class_names": self.model_names,
            "load_time_seconds": round(self.load_time, 2) if self.load_time else None,
            "confidence_threshold": self.confidence_threshold,
        }

