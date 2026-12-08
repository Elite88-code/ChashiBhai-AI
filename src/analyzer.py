"""
Complete Leaf Health Analyzer
Extracts maximum possible information from leaf image
Compatible with MobileNetV3-Small preprocessing
"""

import cv2
import numpy as np

class LeafHealthAnalyzer:
    """Complete leaf analysis - extracts all possible information from image"""
    
    def __init__(self):
        """Initialize analyzer"""
        pass
    
    def preprocess_for_analysis(self, image):
        """
        Prepare image for analysis (same as MobileNetV3 preprocessing)
        
        Args:
            image: BGR image
        
        Returns:
            RGB image ready for analysis
        """
        # Resize to 224x224 for consistency with model
        resized = cv2.resize(image, (224, 224))
        # Convert to RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        return rgb, resized
    
    def analyze_all(self, image):
        """
        Main function - analyze everything possible from leaf image
        
        Args:
            image: BGR image of leaf
        
        Returns:
            dict: Complete analysis report
        """
        # Preprocess for analysis
        rgb, resized = self.preprocess_for_analysis(image)
        
        # Convert color spaces
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
        
        # Run all analyses
        color_analysis = self.analyze_color(rgb, hsv, lab)
        nutrient_analysis = self.analyze_nutrients(rgb, hsv)
        results = {
            "basic_info": self.get_basic_info(resized),
            "color_analysis": color_analysis,
            "texture_analysis": self.analyze_texture(gray),
            "damage_analysis": self.analyze_damage(resized, hsv),
            "health_scores": self.calculate_health_scores(resized, gray, hsv, color_analysis),
            "nutrient_analysis": nutrient_analysis,
            "water_analysis": self.analyze_water_status(gray, resized),
            "environment_indicators": self.analyze_environment(hsv, gray),
            "disease_indicators": self.analyze_disease_indicators(resized, hsv),
            "recommendations": self.generate_recommendations(resized, hsv, gray, nutrient_analysis)
        }
        
        return results
    
    def get_basic_info(self, image):
        """Basic image information"""
        h, w = image.shape[:2]
        total_pixels = h * w
        
        # Calculate leaf area (approximate - green pixels)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lower_green = np.array([35, 40, 40])
        upper_green = np.array([85, 255, 255])
        green_mask = cv2.inRange(hsv, lower_green, upper_green)
        leaf_area = (np.sum(green_mask > 0) / total_pixels) * 100
        
        return {
            "image_size": f"{w}x{h} pixels",
            "total_pixels": total_pixels,
            "leaf_area_percentage": round(leaf_area, 1),
            "aspect_ratio": round(w/h, 2)
        }
    
    def analyze_color(self, rgb, hsv, lab):
        """Comprehensive color analysis - only on leaf area (green pixels)"""
        
        # Create green mask to isolate leaf (very broad range)
        lower_green = np.array([20, 10, 10])
        upper_green = np.array([100, 255, 255])
        green_mask = cv2.inRange(hsv, lower_green, upper_green)
        
        # If no green pixels, fall back to whole image
        if np.sum(green_mask > 0) == 0:
            green_mask = np.ones_like(green_mask) * 255
        
        # Calculate averages only on green (leaf) pixels
        avg_r = np.mean(rgb[:,:,0][green_mask > 0]) if np.sum(green_mask > 0) > 0 else np.mean(rgb[:,:,0])
        avg_g = np.mean(rgb[:,:,1][green_mask > 0]) if np.sum(green_mask > 0) > 0 else np.mean(rgb[:,:,1])
        avg_b = np.mean(rgb[:,:,2][green_mask > 0]) if np.sum(green_mask > 0) > 0 else np.mean(rgb[:,:,2])
        
        # HSV analysis
        avg_hue = np.mean(hsv[:,:,0][green_mask > 0]) if np.sum(green_mask > 0) > 0 else np.mean(hsv[:,:,0])
        avg_saturation = np.mean(hsv[:,:,1][green_mask > 0]) if np.sum(green_mask > 0) > 0 else np.mean(hsv[:,:,1])
        avg_value = np.mean(hsv[:,:,2][green_mask > 0]) if np.sum(green_mask > 0) > 0 else np.mean(hsv[:,:,2])
        
        # LAB analysis (for nutrient deficiency)
        avg_l = np.mean(lab[:,:,0][green_mask > 0]) if np.sum(green_mask > 0) > 0 else np.mean(lab[:,:,0])
        avg_a = np.mean(lab[:,:,1][green_mask > 0]) if np.sum(green_mask > 0) > 0 else np.mean(lab[:,:,1])
        avg_b_lab = np.mean(lab[:,:,2][green_mask > 0]) if np.sum(green_mask > 0) > 0 else np.mean(lab[:,:,2])
        
        # Color classification
        if avg_g > avg_r and avg_g > avg_b:
            dominant_color = "Green"
        elif avg_r > avg_g and avg_r > avg_b:
            dominant_color = "Red/Brown"
        elif avg_b > avg_g and avg_b > avg_r:
            dominant_color = "Blue/Purple"
        else:
            dominant_color = "Mixed"
        
        # Green intensity level
        if avg_g > 150:
            green_level = "Dark Green (High chlorophyll)"
            chlorophyll_score = 90
        elif avg_g > 100:
            green_level = "Medium Green (Normal)"
            chlorophyll_score = 70
        elif avg_g > 60:
            green_level = "Light Green (Low chlorophyll)"
            chlorophyll_score = 50
        else:
            green_level = "Yellow/Pale (Severe deficiency)"
            chlorophyll_score = 25
        
        return {
            "dominant_color": dominant_color,
            "green_intensity": round(avg_g, 1),
            "red_intensity": round(avg_r, 1),
            "blue_intensity": round(avg_b, 1),
            "green_level": green_level,
            "chlorophyll_score": chlorophyll_score,
            "hue": round(avg_hue, 1),
            "saturation": round(avg_saturation, 1),
            "brightness": round(avg_value, 1),
            "lab_l": round(avg_l, 1),
            "lab_a": round(avg_a, 1),
            "lab_b": round(avg_b_lab, 1)
        }
    
    def analyze_texture(self, gray):
        """Texture and surface analysis"""
        # Sharpness (Laplacian variance)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # Contrast
        contrast = gray.std()
        
        # Smoothness
        smoothness = 1 - (1 / (1 + laplacian_var))
        
        # Edge detection
        edges = cv2.Canny(gray, 50, 150)
        edge_percentage = (np.sum(edges > 0) / edges.size) * 100
        
        # Texture classification
        if laplacian_var > 500:
            texture = "Crisp/Clear (Healthy)"
            texture_score = 90
        elif laplacian_var > 200:
            texture = "Normal"
            texture_score = 70
        elif laplacian_var > 50:
            texture = "Soft/Dull (Possible stress)"
            texture_score = 45
        else:
            texture = "Blurred/Wilted (Severe stress)"
            texture_score = 20
        
        return {
            "texture_type": texture,
            "texture_score": texture_score,
            "sharpness": round(laplacian_var, 1),
            "contrast": round(contrast, 1),
            "smoothness": round(smoothness, 3),
            "edge_percentage": round(edge_percentage, 1),
            "crispness": "High" if laplacian_var > 400 else "Medium" if laplacian_var > 150 else "Low"
        }
    
    def analyze_damage(self, image, hsv):
        """Damage and disease detection"""
        total_pixels = image.shape[0] * image.shape[1]
        
        # Detect brown spots (fungal/bacterial)
        lower_brown = np.array([10, 50, 50])
        upper_brown = np.array([30, 255, 200])
        brown_mask = cv2.inRange(hsv, lower_brown, upper_brown)
        brown_percentage = (np.sum(brown_mask > 0) / total_pixels) * 100
        
        # Detect yellow areas (nutrient/water issues)
        lower_yellow = np.array([20, 100, 100])
        upper_yellow = np.array([40, 255, 255])
        yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
        yellow_percentage = (np.sum(yellow_mask > 0) / total_pixels) * 100
        
        # Detect white/powdery (mildew)
        lower_white = np.array([0, 0, 150])
        upper_white = np.array([180, 50, 255])
        white_mask = cv2.inRange(hsv, lower_white, upper_white)
        white_percentage = (np.sum(white_mask > 0) / total_pixels) * 100
        
        # Detect black spots (advanced rot)
        lower_black = np.array([0, 0, 0])
        upper_black = np.array([180, 255, 50])
        black_mask = cv2.inRange(hsv, lower_black, upper_black)
        black_percentage = (np.sum(black_mask > 0) / total_pixels) * 100
        
        # Detect holes (insect damage)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hole_count = len([c for c in contours if cv2.contourArea(c) < 500])
        
        # Damage severity
        total_damage = brown_percentage + yellow_percentage + white_percentage + black_percentage
        if total_damage < 2:
            severity = "Minimal"
            damage_score = 95
        elif total_damage < 10:
            severity = "Mild"
            damage_score = 75
        elif total_damage < 25:
            severity = "Moderate"
            damage_score = 55
        elif total_damage < 50:
            severity = "Severe"
            damage_score = 30
        else:
            severity = "Critical"
            damage_score = 10
        
        return {
            "brown_spots_percentage": round(brown_percentage, 2),
            "yellow_areas_percentage": round(yellow_percentage, 2),
            "powdery_mildew_percentage": round(white_percentage, 2),
            "black_spots_percentage": round(black_percentage, 2),
            "hole_count": hole_count,
            "total_damage_percentage": round(total_damage, 2),
            "damage_severity": severity,
            "damage_score": damage_score
        }
    
    def calculate_health_scores(self, image, gray, hsv, color_analysis):
        """Calculate various health scores"""
        # Color health score (based on green intensity from leaf only, scaled for better range)
        avg_g = color_analysis['green_intensity']
        color_score = min(100, (avg_g / 200) * 100)  # Scale to 200 for better scores
        
        # Texture health score
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        texture_score = min(100, (laplacian_var / 1000) * 100)
        
        # Damage score
        lower_brown = np.array([10, 50, 50])
        upper_brown = np.array([30, 255, 200])
        brown_mask = cv2.inRange(hsv, lower_brown, upper_brown)
        damage_percentage = (np.sum(brown_mask > 0) / brown_mask.size) * 100
        damage_score = max(0, 100 - damage_percentage)
        
        # Overall health
        overall_score = (color_score * 0.5) + (texture_score * 0.2) + (damage_score * 0.3)
        
        # Health classification
        if overall_score >= 80:
            status = "Excellent"
            message = "Plant is very healthy"
            color_code = "🟢"
        elif overall_score >= 60:
            status = "Good"
            message = "Plant is doing well"
            color_code = "🟡"
        elif overall_score >= 40:
            status = "Fair"
            message = "Plant needs attention"
            color_code = "🟠"
        elif overall_score >= 20:
            status = "Poor"
            message = "Plant is stressed"
            color_code = "🔴"
        else:
            status = "Critical"
            message = "Immediate care needed"
            color_code = "⚫"
        
        return {
            "color_health_score": round(color_score, 1),
            "texture_health_score": round(texture_score, 1),
            "damage_health_score": round(damage_score, 1),
            "overall_health_score": round(overall_score, 1),
            "health_status": status,
            "health_message": message,
            "health_color_code": color_code
        }
    
    def analyze_nutrients(self, rgb, hsv):
        """Nutrient deficiency analysis based on color - only on leaf area"""
        
        # Create green mask
        lower_green = np.array([20, 10, 10])
        upper_green = np.array([100, 255, 255])
        green_mask = cv2.inRange(hsv, lower_green, upper_green)
        
        # If no green pixels, fall back
        if np.sum(green_mask > 0) == 0:
            green_mask = np.ones_like(green_mask) * 255
        
        # Calculate averages only on leaf
        avg_g = np.mean(rgb[:,:,1][green_mask > 0]) if np.sum(green_mask > 0) > 0 else np.mean(rgb[:,:,1])
        avg_r = np.mean(rgb[:,:,0][green_mask > 0]) if np.sum(green_mask > 0) > 0 else np.mean(rgb[:,:,0])
        avg_saturation = np.mean(hsv[:,:,1][green_mask > 0]) if np.sum(green_mask > 0) > 0 else np.mean(hsv[:,:,1])
        
        # Convert to LAB for better nutrient analysis
        lab = cv2.cvtColor(np.uint8(np.stack([rgb[:,:,0], rgb[:,:,1], rgb[:,:,2]], axis=-1)), cv2.COLOR_RGB2LAB)
        avg_l = np.mean(lab[:,:,0][green_mask > 0]) if np.sum(green_mask > 0) > 0 else np.mean(lab[:,:,0])
        avg_a = np.mean(lab[:,:,1][green_mask > 0]) if np.sum(green_mask > 0) > 0 else np.mean(lab[:,:,1])
        avg_b_lab = np.mean(lab[:,:,2][green_mask > 0]) if np.sum(green_mask > 0) > 0 else np.mean(lab[:,:,2])
        
        # Nitrogen (based on greenness)
        if avg_g > 150:
            nitrogen = "Sufficient (Dark green)"
            nitrogen_score = 90
        elif avg_g > 100:
            nitrogen = "Moderate (Normal green)"
            nitrogen_score = 70
        elif avg_g > 60:
            nitrogen = "Deficient (Light green)"
            nitrogen_score = 45
        else:
            nitrogen = "Severely deficient (Yellow)"
            nitrogen_score = 20
        
        # Phosphorus (based on purple/red tint)
        if avg_r > avg_g * 1.2:
            phosphorus = "Possible deficiency (Purple tint)"
            phosphorus_score = 40
        else:
            phosphorus = "Likely sufficient"
            phosphorus_score = 80
        
        # Potassium (based on yellow/brown edges - approximated by saturation)
        if avg_saturation > 150:
            potassium = "Possible deficiency (High saturation)"
            potassium_score = 45
        else:
            potassium = "Likely sufficient"
            potassium_score = 80
        
        # Magnesium (based on interveinal chlorosis - yellowing in LAB b*)
        if avg_b_lab > 135:
            magnesium = "Possible deficiency (Yellow tint)"
            magnesium_score = 50
        else:
            magnesium = "Likely sufficient"
            magnesium_score = 85
        
        # Chlorophyll content
        if avg_g > 150:
            chlorophyll = "High"
            chlorophyll_score = 90
        elif avg_g > 100:
            chlorophyll = "Medium"
            chlorophyll_score = 65
        else:
            chlorophyll = "Low"
            chlorophyll_score = 35
        
        return {
            "nitrogen_status": nitrogen,
            "nitrogen_score": nitrogen_score,
            "phosphorus_status": phosphorus,
            "phosphorus_score": phosphorus_score,
            "potassium_status": potassium,
            "potassium_score": potassium_score,
            "magnesium_status": magnesium,
            "magnesium_score": magnesium_score,
            "chlorophyll_level": chlorophyll,
            "chlorophyll_score": chlorophyll_score,
            "greenness_index": round(avg_g, 1)
        }
    
    def analyze_water_status(self, gray, image):
        """Water status analysis from texture and color"""
        # Wilt detection (texture based)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        if laplacian_var > 400:
            water_status = "Optimal (Crisp texture)"
            water_level = "Well-watered"
            water_score = 90
        elif laplacian_var > 200:
            water_status = "Adequate (Normal texture)"
            water_level = "Sufficient"
            water_score = 75
        elif laplacian_var > 80:
            water_status = "Slight stress (Softer texture)"
            water_level = "Needs water soon"
            water_score = 50
        else:
            water_status = "Severe stress (Wilted/Drooping)"
            water_level = "Water immediately"
            water_score = 25
        
        # Turgor pressure (estimated from brightness)
        avg_brightness = np.mean(gray)
        if avg_brightness > 150:
            turgor = "Good"
        elif avg_brightness > 100:
            turgor = "Moderate"
        else:
            turgor = "Low (Wilting)"
        
        return {
            "water_status": water_status,
            "water_level": water_level,
            "water_score": water_score,
            "turgor_pressure": turgor,
            "texture_based_wilt": "Yes" if laplacian_var < 100 else "No"
        }
    
    def analyze_environment(self, hsv, gray):
        """Environmental stress indicators"""
        avg_saturation = np.mean(hsv[:,:,1])
        avg_brightness = np.mean(gray)
        
        # Light stress
        if avg_brightness > 200:
            light_stress = "High light intensity (Possible sunburn)"
            light_score = 60
        elif avg_brightness < 80:
            light_stress = "Low light (May need more sun)"
            light_score = 50
        else:
            light_stress = "Normal light conditions"
            light_score = 85
        
        # Temperature stress (estimated from color)
        if avg_saturation > 180:
            temp_stress = "Possible heat stress (Faded color)"
            temp_score = 55
        else:
            temp_stress = "Normal temperature conditions"
            temp_score = 85
        
        # Humidity indicator
        if avg_saturation < 80:
            humidity = "Low humidity (Dry air)"
        elif avg_saturation > 180:
            humidity = "High humidity (Humid conditions)"
        else:
            humidity = "Normal humidity"
        
        return {
            "light_condition": light_stress,
            "light_score": light_score,
            "temperature_stress": temp_stress,
            "temperature_score": temp_score,
            "humidity_indicator": humidity,
            "brightness_level": round(avg_brightness, 1),
            "saturation_level": round(avg_saturation, 1)
        }
    
    def analyze_disease_indicators(self, image, hsv):
        """Specific disease pattern detection"""
        diseases_detected = []
        disease_confidence = []
        
        total_pixels = image.shape[0] * image.shape[1]
        
        # Leaf Spot (brown circular spots)
        lower_brown = np.array([10, 50, 50])
        upper_brown = np.array([30, 255, 200])
        brown_mask = cv2.inRange(hsv, lower_brown, upper_brown)
        brown_percentage = (np.sum(brown_mask > 0) / total_pixels) * 100
        
        if brown_percentage > 5:
            diseases_detected.append("Leaf Spot Disease (Brown spots detected)")
            disease_confidence.append(min(95, brown_percentage * 5))
        
        # Rust disease (orange/brown powdery)
        lower_orange = np.array([5, 100, 100])
        upper_orange = np.array([20, 255, 255])
        orange_mask = cv2.inRange(hsv, lower_orange, upper_orange)
        orange_percentage = (np.sum(orange_mask > 0) / total_pixels) * 100
        
        if orange_percentage > 3:
            diseases_detected.append("Rust Disease (Orange powdery spots)")
            disease_confidence.append(min(95, orange_percentage * 8))
        
        # Powdery Mildew (white powdery)
        lower_white = np.array([0, 0, 150])
        upper_white = np.array([180, 50, 255])
        white_mask = cv2.inRange(hsv, lower_white, upper_white)
        white_percentage = (np.sum(white_mask > 0) / total_pixels) * 100
        
        if white_percentage > 5:
            diseases_detected.append("Powdery Mildew (White powdery coating)")
            disease_confidence.append(min(95, white_percentage * 6))
        
        # Yellowing (nutrient deficiency or virus)
        lower_yellow = np.array([20, 100, 100])
        upper_yellow = np.array([40, 255, 255])
        yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
        yellow_percentage = (np.sum(yellow_mask > 0) / total_pixels) * 100
        
        if yellow_percentage > 15:
            diseases_detected.append("Severe Yellowing (Nutrient deficiency or virus)")
            disease_confidence.append(min(90, yellow_percentage * 3))
        elif yellow_percentage > 5:
            diseases_detected.append("Mild Yellowing (Possible nutrient issue)")
            disease_confidence.append(min(80, yellow_percentage * 5))
        
        if not diseases_detected:
            diseases_detected.append("No visible disease patterns detected")
            disease_confidence.append(95)
        
        return {
            "detected_diseases": diseases_detected,
            "disease_confidence": disease_confidence,
            "primary_indicator": diseases_detected[0] if diseases_detected else "None"
        }
    
    def generate_recommendations(self, image, hsv, gray, nutrient_analysis):
        """Generate care recommendations based on analysis with nutrient-specific medicine tips"""
        recommendations = []
        urgent = []
        
        # ========== NUTRIENT-BASED MEDICINE RECOMMENDATIONS ==========
        
        # Nitrogen deficiency medicine
        nitrogen_status = nutrient_analysis.get('nitrogen_status', '')
        nitrogen_score = nutrient_analysis.get('nitrogen_score', 100)
        
        if nitrogen_score < 45:
            recommendations.append("🧪 NITROGEN DEFICIENCY - Apply urea (46% N) or NPK fertilizer (20-20-20) every 7-10 days")
            urgent.append("Nitrogen deficiency detected")
        elif nitrogen_score < 70:
            recommendations.append("🌱 NITROGEN LOW - Use diluted urea spray (2%) or liquid fertilizer in 15-day intervals")
        
        # Phosphorus deficiency medicine
        phosphorus_status = nutrient_analysis.get('phosphorus_status', '')
        phosphorus_score = nutrient_analysis.get('phosphorus_score', 100)
        
        if phosphorus_score < 50:
            recommendations.append("🧪 PHOSPHORUS DEFICIENCY - Apply DAP (Diammonium Phosphate) fertilizer or bone meal")
            urgent.append("Phosphorus deficiency detected")
        
        # Potassium deficiency medicine
        potassium_status = nutrient_analysis.get('potassium_status', '')
        potassium_score = nutrient_analysis.get('potassium_score', 100)
        
        if potassium_score < 50:
            recommendations.append("🧪 POTASSIUM DEFICIENCY - Apply MOP (Muriate of Potash) or potassium nitrate solution")
            urgent.append("Potassium deficiency detected")
        
        # Magnesium deficiency medicine
        magnesium_status = nutrient_analysis.get('magnesium_status', '')
        magnesium_score = nutrient_analysis.get('magnesium_score', 100)
        
        if magnesium_score < 60:
            recommendations.append("🧪 MAGNESIUM DEFICIENCY - Use Epsom salt spray: 2 tbsp per gallon of water, apply weekly")
            recommendations.append("💧 Alternative: Foliar spray with 1% MgSO₄ solution every 10 days")
        
        # Chlorophyll analysis for overall nutrient health
        chlorophyll_score = nutrient_analysis.get('chlorophyll_score', 100)
        
        if chlorophyll_score < 50:
            recommendations.append("🌿 LOW CHLOROPHYLL - Use chelated micronutrients (Fe, Zn, Mn) to boost photosynthesis")
            recommendations.append("☀️ Ensure 6+ hours of bright indirect light daily")
        
        # ========== DISEASE & WATER-BASED RECOMMENDATIONS ==========
        
        # Disease-based recommendations
        lower_brown = np.array([10, 50, 50])
        upper_brown = np.array([30, 255, 200])
        brown_mask = cv2.inRange(hsv, lower_brown, upper_brown)
        brown_percentage = (np.sum(brown_mask > 0) / brown_mask.size) * 100
        
        if brown_percentage > 5:
            recommendations.append("🦠 BROWN SPOTS/LEAF SPOT - Apply fungicide (Copper oxychloride or Mancozeb) every 10 days")
            urgent.append("Fungicide needed")
        
        lower_white = np.array([0, 0, 150])
        upper_white = np.array([180, 50, 255])
        white_mask = cv2.inRange(hsv, lower_white, upper_white)
        white_percentage = (np.sum(white_mask > 0) / white_mask.size) * 100
        
        if white_percentage > 5:
            recommendations.append("❄️ POWDERY MILDEW - Apply sulfur dust or neem oil spray weekly")
            recommendations.append("💨 Improve air circulation around plant")
        
        # Water-based recommendations
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        if laplacian_var < 100:
            recommendations.append("💧 WILTING DETECTED - Water immediately. Check soil moisture daily until recovery")
            urgent.append("Water immediately")
        elif laplacian_var > 500:
            recommendations.append("✅ Watering schedule is optimal - maintain current routine")
        
        # Light recommendations
        avg_brightness = np.mean(gray)
        if avg_brightness > 200:
            recommendations.append("☀️ SUNBURN RISK - Provide 30-40% shade cloth or move away from direct afternoon sun")
        elif avg_brightness < 80:
            recommendations.append("💡 INSUFFICIENT LIGHT - Move to brighter location or provide 12-14 hrs of grow lights")
        
        # General recommendations
        if len(recommendations) == 0:
            recommendations.append("✅ Plant appears healthy - Continue current care routine")
        
        recommendations.append("🔍 Monitor plant weekly and adjust treatments based on improvement")
        
        return {
            "recommendations": recommendations,
            "urgent_actions": urgent,
            "has_urgent": len(urgent) > 0
        }
    
    def get_full_report(self, image):
        """Generate complete readable report with all information"""
        analysis = self.analyze_all(image)
        
        return {
            "basic_info": analysis["basic_info"],
            "color": analysis["color_analysis"],
            "texture": analysis["texture_analysis"],
            "damage": analysis["damage_analysis"],
            "health": analysis["health_scores"],
            "nutrients": analysis["nutrient_analysis"],
            "water": analysis["water_analysis"],
            "environment": analysis["environment_indicators"],
            "diseases": analysis["disease_indicators"],
            "recommendations": analysis["recommendations"]
        }
