"""
Utility functions for image processing and file handling
Works on Windows, Ubuntu, and macOS
"""

import os
import cv2
import numpy as np
from datetime import datetime
from src.config import IMAGE_SIZE, LOGS_DIR, RESULTS_DIR, CAPTURED_DIR, IS_WINDOWS

def preprocess_image(image, target_size=IMAGE_SIZE):
    """
    Preprocess image for model input
    
    Steps:
    1. Resize to target size
    2. Convert BGR to RGB (OpenCV uses BGR)
    3. Normalize pixel values to 0-1
    4. Add batch dimension
    
    Args:
        image: Input image (numpy array)
        target_size: Tuple of (height, width)
    
    Returns:
        Preprocessed image ready for model input
    """
    # Resize
    resized = cv2.resize(image, target_size)
    
    # Convert BGR to RGB
    rgb_image = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    
    # Normalize to 0-1 range
    normalized = rgb_image.astype(np.float32) / 255.0
    
    # Add batch dimension (model expects 4D input)
    batch_input = np.expand_dims(normalized, axis=0)
    
    return batch_input

def save_image(image, folder_path=None, prefix="captured"):
    """
    Save image to disk with timestamp
    
    Args:
        image: Image to save
        folder_path: Destination folder (default: CAPTURED_DIR)
        prefix: Filename prefix
    
    Returns:
        Full path of saved image
    """
    if folder_path is None:
        folder_path = CAPTURED_DIR
    
    # Create folder if not exists
    os.makedirs(folder_path, exist_ok=True)
    
    # Generate filename with timestamp (remove Windows-incompatible chars)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{prefix}_{timestamp}.jpg"
    filepath = os.path.join(folder_path, filename)
    
    # Save image
    cv2.imwrite(filepath, image)
    
    return filepath

def save_result_to_file(result_text, filename="detections.txt"):
    """
    Save detection result to log file
    
    Args:
        result_text: Text to save
        filename: Log file name
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    filepath = os.path.join(RESULTS_DIR, filename)
    
    with open(filepath, 'a', encoding='utf-8') as f:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"[{timestamp}] {result_text}\n")

def log_message(message, level="INFO"):
    """
    Write log message to log file
    
    Args:
        message: Log message
        level: Log level (INFO, ERROR, WARNING)
    """
    os.makedirs(LOGS_DIR, exist_ok=True)
    log_path = os.path.join(LOGS_DIR, "app.log")
    
    with open(log_path, 'a', encoding='utf-8') as f:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"[{timestamp}] [{level}] {message}\n")
    
    # Also print to console
    print(f"[{level}] {message}")

def draw_text_on_image(image, text, position, color=(0, 255, 0), font_scale=0.7):
    """
    Draw text on image
    
    Args:
        image: Input image
        text: Text to draw
        position: (x, y) tuple
        color: BGR color tuple
        font_scale: Font size
    
    Returns:
        Image with text drawn
    """
    result = image.copy()
    cv2.putText(result, text, position, 
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 2)
    return result


def get_leaf_bounding_box(image):
    """
    Find the largest green leaf-like region and return a bounding box.

    Args:
        image: Input BGR image

    Returns:
        tuple or None: (x, y, w, h) if a leaf region is found, otherwise None
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower_green = np.array([25, 35, 35])
    upper_green = np.array([95, 255, 255])
    mask = cv2.inRange(hsv, lower_green, upper_green)

    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 1500:
        return None

    x, y, w, h = cv2.boundingRect(largest)
    return x, y, w, h


def draw_leaf_box(image, bbox, label="Leaf region", color=(0, 255, 0), thickness=2):
    """
    Draw a leaf bounding box on the image.

    Args:
        image: Input image
        bbox: Tuple (x, y, w, h)
        label: Label text
        color: BGR color for the box
        thickness: Line thickness

    Returns:
        Image with bounding box drawn
    """
    result = image.copy()
    if bbox is None:
        return result

    x, y, w, h = bbox
    cv2.rectangle(result, (x, y), (x + w, y + h), color, thickness)
    cv2.putText(result, label, (x, max(y - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return result