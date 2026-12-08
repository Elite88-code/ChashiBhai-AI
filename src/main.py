"""
AI Plant Health Detector - Main Program
Complete leaf health analysis system with fixed-size image window
"""

import os
import sys
import cv2
import numpy as np
from datetime import datetime

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.detector import PlantDetector
from src.camera import CameraHandler
from src.utils import log_message, save_result_to_file, get_leaf_bounding_box
from src.config import DISEASES
from src.analyzer import LeafHealthAnalyzer

def print_banner():
    """Display program banner"""
    print("\n" + "="*70)
    print("   🌿🌿🌿 AI PLANT HEALTH DETECTOR 🌿🌿🌿")
    print("   Complete Leaf Health Analysis System")
    print("="*70 + "\n")

def select_from_file():
    """
    Open file dialog to select image
    
    Returns:
        tuple: (image, filepath) or (None, None) if cancelled
    """
    try:
        from tkinter import Tk, filedialog
        
        root = Tk()
        root.withdraw()
        root.attributes('-topmost', True)
        
        file_path = filedialog.askopenfilename(
            title="Select Plant Leaf Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp"),
                ("All files", "*.*")
            ]
        )
        
        root.destroy()
        
        if file_path:
            image = cv2.imread(file_path)
            if image is None:
                log_message(f"Cannot read image: {file_path}", "ERROR")
                return None, None
            return image, file_path
        
        return None, None
        
    except Exception as e:
        log_message(f"File dialog error: {e}", "ERROR")
        print("\n❌ Could not open file dialog")
        print("Please use option 1 (Camera)")
        return None, None

def print_final_report(disease_info, confidence, source, health_report):
    """
    Print beautiful final report with all information
    """
    print("\n" + "="*70)
    print("🌿🌿🌿 FINAL HEALTH REPORT 🌿🌿🌿")
    print("="*70)
    
    # Header with source and time
    print(f"📋 Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"📸 Image Source: {source}")
    print("-"*70)
    
    # ========== SECTION 1: DISEASE DETECTION ==========
    print("\n🔬 SECTION 1: DISEASE DETECTION")
    print("-"*50)
    
    # Confidence bar
    conf_bar = "█" * int(confidence / 5) + "░" * (20 - int(confidence / 5))
    
    print(f"   🌿 Disease Name     : {disease_info['name']}")
    print(f"   📊 Confidence       : {confidence:.1f}% {conf_bar}")
    print(f"   💊 Immediate Advice : {disease_info['advice']}")
    
    # ========== SECTION 2: OVERALL HEALTH ==========
    h = health_report['health']
    print("\n🏥 SECTION 2: OVERALL HEALTH STATUS")
    print("-"*50)
    
    # Health meter
    score = h['overall_health_score']
    if score >= 80:
        status_icon = "🟢 EXCELLENT"
    elif score >= 60:
        status_icon = "🟡 GOOD"
    elif score >= 40:
        status_icon = "🟠 FAIR"
    elif score >= 20:
        status_icon = "🔴 POOR"
    else:
        status_icon = "⚫ CRITICAL"
    
    health_bar = "█" * int(score / 5) + "░" * (20 - int(score / 5))
    print(f"   📊 Health Score     : {score}/100 {health_bar}")
    print(f"   🏷️  Status          : {status_icon}")
    print(f"   💬 Message         : {h['health_message']}")
    
    # ========== SECTION 3: DAMAGE ANALYSIS ==========
    d = health_report['damage']
    print("\n⚠️ SECTION 3: DAMAGE ANALYSIS")
    print("-"*50)
    
    print(f"   🟤 Brown Spots     : {d['brown_spots_percentage']}%")
    print(f"   🟡 Yellow Areas    : {d['yellow_areas_percentage']}%")
    print(f"   ⚪ Powdery Mildew  : {d['powdery_mildew_percentage']}%")
    print(f"   ⚫ Black Spots     : {d['black_spots_percentage']}%")
    print(f"   🕳️  Holes Found     : {d['hole_count']}")
    print(f"   📊 Total Damage    : {d['total_damage_percentage']}%")
    print(f"   🚨 Severity        : {d['damage_severity']}")
    
    # ========== SECTION 4: NUTRIENT STATUS ==========
    n = health_report['nutrients']
    print("\n🥬 SECTION 4: NUTRIENT STATUS (Estimated)")
    print("-"*50)
    
    # Nitrogen meter
    n_score = n.get('nitrogen_score', 50)
    n_bar = "█" * int(n_score / 10) + "░" * (10 - int(n_score / 10))
    print(f"   🌱 Nitrogen       : {n['nitrogen_status']} [{n_bar}]")
    print(f"   🍃 Chlorophyll    : {n['chlorophyll_level']}")
    
    # ========== SECTION 5: WATER STATUS ==========
    w = health_report['water']
    print("\n💧 SECTION 5: WATER STATUS")
    print("-"*50)
    
    w_score = w.get('water_score', 70)
    w_bar = "█" * int(w_score / 10) + "░" * (10 - int(w_score / 10))
    print(f"   💧 Status         : {w['water_status']} [{w_bar}]")
    print(f"   💪 Turgor Pressure: {w['turgor_pressure']}")
    
    # ========== SECTION 6: ENVIRONMENT ==========
    e = health_report['environment']
    print("\n🌍 SECTION 6: ENVIRONMENT INDICATORS")
    print("-"*50)
    print(f"   ☀️ Light          : {e['light_condition']}")
    print(f"   🌡️ Temperature    : {e['temperature_stress']}")
    
    # ========== SECTION 7: DISEASE DETECTION ==========
    dis = health_report['diseases']
    print("\n🦠 SECTION 7: DISEASE DETECTION")
    print("-"*50)
    for i, disease in enumerate(dis['detected_diseases'], 1):
        print(f"   {i}. {disease}")
    
    # ========== SECTION 8: RECOMMENDATIONS ==========
    rec = health_report['recommendations']
    print("\n💡 SECTION 8: CARE RECOMMENDATIONS")
    print("-"*50)
    
    if isinstance(rec, dict):
        for i, r in enumerate(rec.get('recommendations', []), 1):
            print(f"   {i}. {r}")
    elif isinstance(rec, list):
        for i, r in enumerate(rec, 1):
            print(f"   {i}. {r}")
    
    # ========== FOOTER ==========
    print("\n" + "="*70)
    print("📝 NOTE: This analysis is based on visual estimation only.")
    print("🌿 Keep monitoring your plant regularly for best results.")
    print("="*70)
    print("\n✅ Report Complete! 🌿")
    print("="*70)

def show_result_on_image(image, disease_info, confidence, health_report, leaf_box=None):
    """
    Display results in a polished image window with summary cards and health graphs.
    Controls: Press any key to close.
    """

    WINDOW_WIDTH = 1000
    WINDOW_HEIGHT = 760
    canvas = np.ones((WINDOW_HEIGHT, WINDOW_WIDTH, 3), dtype=np.uint8) * 245

    def draw_bar(x, y, label, percent, color):
        label = label[:18]
        cv2.putText(canvas, f"{label}", (x, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 80), 1)
        cv2.rectangle(canvas, (x, y + 24), (x + 280, y + 44), (230, 230, 230), -1)
        fill = int(280 * max(0, min(percent, 100)) / 100)
        cv2.rectangle(canvas, (x, y + 24), (x + fill, y + 44), color, -1)
        cv2.putText(canvas, f"{percent:.0f}%", (x + 290, y + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (80, 80, 80), 1)

    def wrap_text(text, max_chars):
        words = text.split()
        lines = []
        line = ""
        for word in words:
            if len(line) + len(word) + 1 <= max_chars:
                line = f"{line} {word}".strip()
            else:
                lines.append(line)
                line = word
        if line:
            lines.append(line)
        return lines

    # ===== HEADER =====
    for i in range(70):
        blend = int(140 + i * 1.4)
        canvas[i, :] = [blend, min(210, 180 + i), max(180, 156 - i)]

    cv2.putText(canvas, "AI PLANT HEALTH DETECTOR", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.putText(canvas, "Complete leaf health summary", (30, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)

    # ===== LEFT PANEL: Leaf Image =====
    card_top = 90
    card_left = 20
    card_right = 620
    card_bottom = 340
    cv2.rectangle(canvas, (card_left, card_top), (card_right, card_bottom), (255, 255, 255), -1)
    cv2.rectangle(canvas, (card_left, card_top), (card_right, card_bottom), (210, 210, 210), 1)
    cv2.rectangle(canvas, (card_left, card_top), (card_right, card_top + 36), (70, 130, 180), -1)
    cv2.putText(canvas, "LEAF IMAGE", (card_left + 16, card_top + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    image_h, image_w = image.shape[:2]
    max_w = card_right - card_left - 40
    max_h = card_bottom - card_top - 60
    scale = min(max_w / image_w, max_h / image_h)
    new_w = int(image_w * scale)
    new_h = int(image_h * scale)
    resized = cv2.resize(image, (new_w, new_h))

    img_x = card_left + ((card_right - card_left) - new_w) // 2
    img_y = card_top + 50
    canvas[img_y:img_y + new_h, img_x:img_x + new_w] = resized

    if leaf_box is not None:
        x, y, w, h = leaf_box
        scale_x = new_w / image_w
        scale_y = new_h / image_h
        box_x = img_x + int(x * scale_x)
        box_y = img_y + int(y * scale_y)
        box_w = int(w * scale_x)
        box_h = int(h * scale_y)
        cv2.rectangle(canvas, (box_x, box_y), (box_x + box_w, box_y + box_h), (0, 200, 0), 2)
        cv2.putText(canvas, "Leaf region", (box_x, max(box_y - 10, 24)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 0), 2)

    # Status badge on image
    badge_text = f"{disease_info['name']} | {confidence:.1f}%"
    badge_w = 16 + int(len(badge_text) * 11)
    badge_x = img_x + 10
    badge_y = img_y + 10
    cv2.rectangle(canvas, (badge_x, badge_y), (badge_x + badge_w, badge_y + 26), (0, 0, 0), -1)
    cv2.putText(canvas, badge_text, (badge_x + 8, badge_y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    # ===== RIGHT PANEL: Summary =====
    right_left = 640
    right_top = 90
    right_right = WINDOW_WIDTH - 20
    right_bottom = 340
    cv2.rectangle(canvas, (right_left, right_top), (right_right, right_bottom), (255, 255, 255), -1)
    cv2.rectangle(canvas, (right_left, right_top), (right_right, right_bottom), (210, 210, 210), 1)
    cv2.rectangle(canvas, (right_left, right_top), (right_right, right_top + 36), (80, 170, 90), -1)
    cv2.putText(canvas, "FINAL RESULT", (right_left + 16, right_top + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    health = health_report.get('health', {})
    water = health_report.get('water', {})
    overall = health.get('overall_health_score', 0)
    status_text = health.get('health_status', 'Unknown')
    status_color = (76, 175, 80) if overall >= 80 else (255, 193, 7) if overall >= 60 else (244, 67, 54)

    cv2.putText(canvas, f"Disease: {disease_info['name']}", (right_left + 18, right_top + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 1)
    cv2.putText(canvas, f"Confidence: {confidence:.1f}%", (right_left + 18, right_top + 100), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 1)
    cv2.putText(canvas, f"Overall Score: {overall:.0f}/100", (right_left + 18, right_top + 130), cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 1)
    cv2.putText(canvas, f"Status: {status_text}", (right_left + 18, right_top + 160), cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 1)

    # Health graph bars
    draw_bar(right_left + 18, right_top + 190, "Color Health", health.get('color_health_score', 0), (40, 120, 215))
    draw_bar(right_left + 18, right_top + 235, "Texture Health", health.get('texture_health_score', 0), (0, 150, 136))
    draw_bar(right_left + 18, right_top + 280, "Damage Score", health.get('damage_health_score', 0), (234, 67, 53))

    # ===== INFO CARDS =====
    bottom_top = 360
    card_h = 150
    card_w = (WINDOW_WIDTH - 60) // 3

    # Damage card
    cv2.rectangle(canvas, (20, bottom_top), (20 + card_w, bottom_top + card_h), (255, 255, 255), -1)
    cv2.rectangle(canvas, (20, bottom_top), (20 + card_w, bottom_top + 32), (234, 67, 53), -1)
    cv2.putText(canvas, "DAMAGE", (30, bottom_top + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    damage = health_report.get('damage', {})
    severity = damage.get('damage_severity', 'Unknown')
    if severity in ['Severe', 'Critical']:
        sev_color = (244, 67, 54)
    elif severity == 'Moderate':
        sev_color = (255, 152, 0)
    else:
        sev_color = (76, 175, 80)
    cv2.putText(canvas, f"Brown: {damage.get('brown_spots_percentage', 0)}%", (30, bottom_top + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1)
    cv2.putText(canvas, f"Yellow: {damage.get('yellow_areas_percentage', 0)}%", (30, bottom_top + 76), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1)
    cv2.putText(canvas, f"Mildew: {damage.get('powdery_mildew_percentage', 0)}%", (30, bottom_top + 100), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1)
    cv2.putText(canvas, f"Sev: {severity}", (30, bottom_top + 124), cv2.FONT_HERSHEY_SIMPLEX, 0.45, sev_color, 1)

    # Nutrients card
    x2 = 40 + card_w
    cv2.rectangle(canvas, (x2, bottom_top), (x2 + card_w, bottom_top + card_h), (255, 255, 255), -1)
    cv2.rectangle(canvas, (x2, bottom_top), (x2 + card_w, bottom_top + 32), (0, 150, 136), -1)
    cv2.putText(canvas, "NUTRIENTS", (x2 + 10, bottom_top + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    nutrients = health_report.get('nutrients', {})
    cv2.putText(canvas, f"Nitrogen: {nutrients.get('nitrogen_status', 'Unknown')}", (x2 + 10, bottom_top + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (60, 60, 60), 1)
    cv2.putText(canvas, f"Phosphorus: {nutrients.get('phosphorus_status', 'Unknown')}", (x2 + 10, bottom_top + 74), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (60, 60, 60), 1)
    cv2.putText(canvas, f"Chlorophyll: {nutrients.get('chlorophyll_level', 'Unknown')}", (x2 + 10, bottom_top + 96), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (60, 60, 60), 1)
    cv2.putText(canvas, f"Water: {water.get('water_level', 'Unknown')}", (x2 + 10, bottom_top + 118), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (60, 60, 60), 1)

    # Environment card
    x3 = 60 + card_w * 2
    cv2.rectangle(canvas, (x3, bottom_top), (x3 + card_w, bottom_top + card_h), (255, 255, 255), -1)
    cv2.rectangle(canvas, (x3, bottom_top), (x3 + card_w, bottom_top + 32), (103, 58, 183), -1)
    cv2.putText(canvas, "ENVIRONMENT", (x3 + 10, bottom_top + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    env = health_report.get('environment', {})
    cv2.putText(canvas, f"Light: {env.get('light_condition', 'Unknown')}", (x3 + 10, bottom_top + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (60, 60, 60), 1)
    cv2.putText(canvas, f"Humidity: {env.get('humidity_indicator', 'Unknown')}", (x3 + 10, bottom_top + 74), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (60, 60, 60), 1)
    cv2.putText(canvas, f"Temp: {env.get('temperature_stress', 'Unknown')}", (x3 + 10, bottom_top + 96), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (60, 60, 60), 1)

    # Recommendations card
    rec_card_top = bottom_top + card_h + 20
    cv2.rectangle(canvas, (20, rec_card_top), (WINDOW_WIDTH - 20, rec_card_top + 140), (255, 255, 255), -1)
    cv2.rectangle(canvas, (20, rec_card_top), (WINDOW_WIDTH - 20, rec_card_top + 32), (255, 167, 38), -1)
    cv2.putText(canvas, "CARE RECOMMENDATIONS", (30, rec_card_top + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    
    recommendations = health_report.get('recommendations', {})
    if isinstance(recommendations, dict):
        rec_list = recommendations.get('recommendations', [])
    elif isinstance(recommendations, list):
        rec_list = recommendations
    else:
        rec_list = [str(recommendations)]

    rec_lines = []
    for item in rec_list[:3]:
        rec_lines.extend(wrap_text(str(item), 50))
        rec_lines.append("")
    rec_lines = rec_lines[:5]
    for idx, line in enumerate(rec_lines):
        cv2.putText(canvas, f"{line}", (30, rec_card_top + 56 + idx * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1)

    footer_y = WINDOW_HEIGHT - 22
    cv2.line(canvas, (20, footer_y - 12), (WINDOW_WIDTH - 20, footer_y - 12), (220, 220, 220), 1)
    cv2.putText(canvas, "Press any key to close", (30, footer_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1)

    window_name = "AI Plant Health Detector - Final Result"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, WINDOW_WIDTH, WINDOW_HEIGHT)
    cv2.imshow(window_name, canvas)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
def main():
    """Main program loop"""
    print_banner()
    
    # Initialize detector
    print("📂 Loading disease detection model...")
    detector = PlantDetector()
    
    if not detector.is_ready():
        print("\n❌ ERROR: Model not loaded!")
        print("Please ensure 'best.pt' is in the 'models' folder")
        return
    
    print("✅ Model ready!")
    
    # Initialize analyzer
    analyzer = LeafHealthAnalyzer()
    print("✅ Health analyzer ready!\n")
    
    # Initialize camera handler
    camera = CameraHandler()
    
    while True:
        print("-"*40)
        print("MAIN MENU")
        print("-"*40)
        print("1. 📸 Take photo from camera")
        print("2. 📁 Select image from file")
        print("3. ❌ Exit program")
        print("-"*40)
        
        choice = input("Enter your choice (1/2/3): ").strip()
        
        image = None
        source = None
        
        if choice == '1':
            # Camera option
            if not camera.is_available():
                print("\n❌ Camera not found!")
                print("Please check your camera connection")
                print("Or use option 2 (Select from file)")
                continue
            
            print("\n🎥 Opening camera...")
            image = camera.preview_and_capture()
            
            if image is None:
                print("❌ No image captured")
                continue
            
            source = "Camera"
            
        elif choice == '2':
            # File option
            print("\n📁 Opening file browser...")
            image, filepath = select_from_file()
            
            if image is None:
                print("❌ No file selected")
                continue
            
            source = f"File: {os.path.basename(filepath)}"
            
        elif choice == '3':
            print("\n👋 Thank you for using AI Plant Health Detector!")
            print("Goodbye! 🌿")
            camera.close()
            break
            
        else:
            print("❌ Invalid choice! Please enter 1, 2, or 3")
            continue
        
        # Process the image
        print("\n🔄 Analyzing image...")
        
        # Disease detection
        class_id, confidence = detector.predict(image)
        
        if class_id is None:
            print("❌ Disease detection failed!")
            continue
        
        disease_info = detector.get_disease_info(class_id)
        
        # Complete health analysis
        health_report = analyzer.get_full_report(image)
        leaf_box = get_leaf_bounding_box(image)
        print_final_report(disease_info, confidence, source, health_report)
        
        # Save to log
        result_text = f"Source: {source} | Disease: {disease_info['name']} | Confidence: {confidence:.1f}% | Health Score: {health_report['health']['overall_health_score']}"
        save_result_to_file(result_text)
        log_message(result_text)
        
        # ========== SHOW ON FIXED-SIZE IMAGE WINDOW ==========
        show_on_image = input("\n📸 Show report on image window? (y/n): ").strip().lower()
        if show_on_image == 'y':
            show_result_on_image(image, disease_info, confidence, health_report, leaf_box)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Program interrupted. Goodbye!")
    except Exception as e:
        log_message(f"Unexpected error: {e}", "ERROR")
        print(f"\n❌ Unexpected error: {e}")