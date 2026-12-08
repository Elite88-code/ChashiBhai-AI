"""
Camera handling functions for capturing images
Works on Windows and Ubuntu
"""

import cv2
from src.config import CAMERA_INDEX, CAPTURED_DIR
from src.utils import log_message, save_image

class CameraHandler:
    """Handle camera operations - cross-platform"""
    
    def __init__(self, camera_index=CAMERA_INDEX):
        """
        Initialize camera handler
        
        Args:
            camera_index: Camera device index (default 0)
        """
        self.camera_index = camera_index
        self.cap = None
    
    def open(self):
        """Open camera connection"""
        try:
            self.cap = cv2.VideoCapture(self.camera_index)
            
            # Try different backends for Windows
            if not self.cap.isOpened():
                if IS_WINDOWS:
                    self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            
            if not self.cap.isOpened():
                log_message("Cannot open camera", "ERROR")
                return False
            
            log_message("Camera opened successfully")
            return True
        except Exception as e:
            log_message(f"Camera error: {e}", "ERROR")
            return False
    
    def close(self):
        """Release camera and close windows"""
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        log_message("Camera released")
    
    def capture_image(self, save_to_disk=True):
        """
        Capture a single image from camera
        
        Args:
            save_to_disk: Whether to save image to disk
        
        Returns:
            numpy array: Captured image or None if failed
        """
        if self.cap is None:
            if not self.open():
                return None
        
        ret, frame = self.cap.read()
        
        if not ret:
            log_message("Failed to capture image", "ERROR")
            return None
        
        if save_to_disk:
            filepath = save_image(frame, CAPTURED_DIR, "captured")
            log_message(f"Image saved: {filepath}")
        
        return frame
    
    def preview_and_capture(self):
        """
        Show camera preview and capture on 'c' press
        
        Returns:
            numpy array: Captured image or None if cancelled
        """
        if self.cap is None:
            if not self.open():
                return None
        
        print("\n📸 Camera Preview Mode")
        print("   Press 'c' to capture image")
        print("   Press 'q' to quit without capturing")
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                log_message("Failed to get frame", "ERROR")
                break
            
            # Add instruction text on frame
            display_frame = frame.copy()
            cv2.putText(display_frame, "Press 'c' to capture, 'q' to quit", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            cv2.imshow("Plant Disease Detector - Camera", display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('c'):
                log_message("Image captured from preview")
                save_image(frame, CAPTURED_DIR, "preview_capture")
                return frame
            
            elif key == ord('q'):
                log_message("Preview cancelled by user")
                break
        
        return None
    
    def is_available(self):
        """Check if camera is available"""
        try:
            test_cap = cv2.VideoCapture(self.camera_index)
            if not test_cap.isOpened() and IS_WINDOWS:
                test_cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            available = test_cap.isOpened()
            test_cap.release()
            return available
        except:
            return False

# Import IS_WINDOWS for backend selection
from src.config import IS_WINDOWS