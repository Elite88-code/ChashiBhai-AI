import os
import sys
import runpy

import numpy as np
import rasterio
from PIL import Image

try:
    import ee
except ImportError:
    ee = None

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
SATELLITE_DIR = os.path.join(ROOT_DIR, "Satelite_Info")
RESULT_DIR = os.path.join(SATELLITE_DIR, "result")
NDVI_FILE = os.path.join(RESULT_DIR, "farm_ndvi.tif")
NDWI_FILE = os.path.join(RESULT_DIR, "farm_ndwi.tif")
HEALTH_MAP_FILE = os.path.join(RESULT_DIR, "health_map.png")


def _ensure_earth_engine_auth():
    if ee is None:
        return False
    try:
        ee.data.getAsset(ee.data.getAsset("projects/earthengine-legacy/assets/COPERNICUS/S2_SR_HARMONIZED"))
        return True
    except Exception:
        try:
            ee.Authenticate()
            ee.Initialize(project="nodal-buckeye-499110-k1")
            return True
        except Exception:
            return False


def _run_satellite_script():
    script_path = os.path.join(SATELLITE_DIR, "main.py")
    if not os.path.exists(script_path):
        raise FileNotFoundError(f"Satellite script not found: {script_path}")

    if ee is not None:
        try:
            ee.Initialize(project="nodal-buckeye-499110-k1")
        except Exception:
            pass

    original_cwd = os.getcwd()
    original_sys_path = list(sys.path)
    try:
        os.chdir(SATELLITE_DIR)
        sys.path.insert(0, SATELLITE_DIR)
        runpy.run_path(script_path, run_name="__main__")
    finally:
        os.chdir(original_cwd)
        sys.path[:] = original_sys_path


def _load_raster(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Raster file not found: {path}")

    with rasterio.open(path) as src:
        data = src.read(1).astype(np.float32)
        if src.nodata is not None:
            data[data == src.nodata] = np.nan
        return data


def _build_health_map_image(ndvi):
    ndvi = np.array(ndvi, dtype=np.float32)
    image = np.zeros((*ndvi.shape, 3), dtype=np.uint8)
    mask = np.isnan(ndvi)
    image[mask] = [220, 220, 220]

    good = ndvi >= 0.6
    medium = (ndvi >= 0.3) & (ndvi < 0.6)
    bad = ndvi < 0.3

    image[good] = [34, 139, 34]
    image[medium] = [255, 215, 0]
    image[bad] = [220, 20, 60]

    return Image.fromarray(image)


def _create_demo_health_map():
    """Create a demo health map for visualization before real data is available."""
    demo_size = (400, 300)
    demo_image = np.zeros((*demo_size, 3), dtype=np.uint8)
    
    rows, cols = demo_size
    for i in range(rows):
        for j in range(cols):
            if i < rows // 3:
                demo_image[i, j] = [34, 139, 34]
            elif i < 2 * rows // 3:
                demo_image[i, j] = [255, 215, 0]
            else:
                demo_image[i, j] = [220, 20, 60]
    
    demo_path = os.path.join(RESULT_DIR, "demo_health_map.png")
    os.makedirs(RESULT_DIR, exist_ok=True)
    Image.fromarray(demo_image).save(demo_path)
    return demo_path


def _ensure_health_map():
    if not os.path.exists(HEALTH_MAP_FILE):
        ndvi = _load_raster(NDVI_FILE)
        image = _build_health_map_image(ndvi)
        os.makedirs(RESULT_DIR, exist_ok=True)
        image.save(HEALTH_MAP_FILE)
    return HEALTH_MAP_FILE


def analyze_satellite():
    if not os.path.exists(NDVI_FILE) or not os.path.exists(NDWI_FILE):
        try:
            _run_satellite_script()
        except Exception as e:
            if not os.path.exists(NDVI_FILE):
                demo_result = {
                    "health_map_png": _create_demo_health_map(),
                    "good_pct": 40.0,
                    "medium_pct": 35.0,
                    "bad_pct": 25.0,
                    "water_good_pct": 65.0,
                    "water_low_pct": 35.0,
                    "dense_pct": 40.0,
                    "medium_veg_pct": 35.0,
                    "sparse_pct": 25.0,
                    "bare_soil_pct": 18.0,
                    "advice": "Demo mode: Real satellite data not available.\\n\\nTo enable full satellite analysis:\\n1. Authenticate with Earth Engine in Satelite_Info/login.py\\n2. Update LAT/LON in Satelite_Info/settings.py\\n3. Click Analyze Satellite again",
                }
                return demo_result

    try:
        ndvi = _load_raster(NDVI_FILE)
        ndwi = _load_raster(NDWI_FILE)
    except Exception as e:
        raise Exception(f"Failed to load satellite raster files: {str(e)}")

    ndvi_data = ndvi[~np.isnan(ndvi)]
    ndwi_data = ndwi[~np.isnan(ndwi)]

    if ndvi_data.size == 0:
        raise ValueError("NDVI image has no valid pixels.")

    total = ndvi_data.size
    good = np.sum(ndvi_data >= 0.6)
    medium = np.sum((ndvi_data >= 0.3) & (ndvi_data < 0.6))
    bad = np.sum(ndvi_data < 0.3)

    dense = np.sum(ndvi_data > 0.6)
    medium_veg = np.sum((ndvi_data > 0.3) & (ndvi_data <= 0.6))
    sparse = np.sum(ndvi_data <= 0.3)
    bare_soil = np.sum(ndvi_data < 0.15)

    if ndwi_data.size == 0:
        water_good = 0
        water_low = 0
        water_total = 1
    else:
        water_total = ndwi_data.size
        water_good = np.sum(ndwi_data > 0.2)
        water_low = np.sum(ndwi_data <= 0.2)

    good_p = (good / total) * 100
    medium_p = (medium / total) * 100
    bad_p = (bad / total) * 100
    dense_p = (dense / total) * 100
    medium_veg_p = (medium_veg / total) * 100
    sparse_p = (sparse / total) * 100
    bare_soil_p = (bare_soil / total) * 100
    water_good_p = (water_good / water_total) * 100
    water_low_p = (water_low / water_total) * 100

    advice = []
    if bad_p > 30:
        advice.append("❗ ফসলের স্বাস্থ্য বিপজ্জনক, জমির মধ্যে ঘনিষ্ঠ ভাবে লক্ষ্য রাখুন।")
    elif bad_p > 10:
        advice.append("⚠️ কিছু অংশে সমস্যা দেখা দিচ্ছে, পর্যবেক্ষণ ও ছোটখাটো ব্যবস্থা নিন।")
    else:
        advice.append("✅ মোটামুটি স্বাস্থ্য ভালো, নিয়মিত পর্যবেক্ষণ চালিয়ে যান।")

    if water_low_p > 40:
        advice.append("💧 পানির ঘাটতির সম্ভাবনা বেশি, সেচ বাড়ান বা পানি সংরক্ষণ করুন।")
    elif water_low_p > 20:
        advice.append("💧 মৃদু পানি স্বাভাবিক নয়, কোথাও পানির চলাচল দেখুন।")
    else:
        advice.append("💧 পানির অবস্থা ভালো।")

    if bare_soil_p > 20:
        advice.append("🏜 খালি মাটির অংশ বেশি, অতিরিক্ত আচ্ছাদন বা কভার ক্রপ ব্যবহার করুন।")
    else:
        advice.append("🌱 জমি বেশিরভাগ অংশে ভালোভাবে জানানো আছে।")

    health_map_png = _ensure_health_map()

    return {
        "health_map_png": health_map_png,
        "good_pct": good_p,
        "medium_pct": medium_p,
        "bad_pct": bad_p,
        "water_good_pct": water_good_p,
        "water_low_pct": water_low_p,
        "dense_pct": dense_p,
        "medium_veg_pct": medium_veg_p,
        "sparse_pct": sparse_p,
        "bare_soil_pct": bare_soil_p,
        "advice": "\n".join(advice),
    }
