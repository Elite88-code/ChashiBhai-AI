"""
Satellite Backend v2 - Standalone Earth Engine Integration
Cloned from Satelite_Info/main.py with proper error handling
"""
import os
import numpy as np
from datetime import datetime, timedelta
from PIL import Image

# Farm coordinates (Bangladesh - Sylhet region)
LAT = 24.908010
LON = 89.148206
AREA = 0.001  # Farm area size
PROJECT_ID = "nodal-buckeye-499110-k1"

# Result directory - standalone, no dependency on Satelite_Info folder
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
RESULT_DIR = os.path.join(ROOT_DIR, "output", "satellite")
os.makedirs(RESULT_DIR, exist_ok=True)

NDVI_FILE = os.path.join(RESULT_DIR, "farm_ndvi.tif")
NDWI_FILE = os.path.join(RESULT_DIR, "farm_ndwi.tif")
HEALTH_MAP_FILE = os.path.join(RESULT_DIR, "health_map.png")


def _create_demo_health_map():
    """Create a demo health map for when satellite data isn't available."""
    demo_size = (400, 300)
    demo_image = np.zeros((*demo_size, 3), dtype=np.uint8)
    
    rows, cols = demo_size
    for i in range(rows):
        for j in range(cols):
            if i < rows // 3:
                demo_image[i, j] = [34, 139, 34]  # Green (good)
            elif i < 2 * rows // 3:
                demo_image[i, j] = [255, 215, 0]  # Yellow (medium)
            else:
                demo_image[i, j] = [220, 20, 60]  # Red (bad)
    
    demo_path = os.path.join(RESULT_DIR, "health_map.png")
    Image.fromarray(demo_image).save(demo_path)
    return demo_path


def _download_satellite_data():
    """
    Download NDVI and NDWI data from Earth Engine.
    This function downloads fresh satellite data directly from Google Earth Engine.
    No dependency on Satelite_Info folder.
    """
    try:
        import ee
        import geemap
    except ImportError:
        raise ImportError("Earth Engine packages not installed. Install: pip install earthengine-api geemap")
    
    try:
        # Try to initialize with existing credentials
        ee.Initialize(project=PROJECT_ID)
    except Exception as init_error:
        try:
            # If that fails, try authentication
            print("Attempting Earth Engine authentication...")
            ee.Authenticate()
            ee.Initialize(project=PROJECT_ID)
        except Exception as auth_error:
            raise Exception(
                f"Earth Engine initialization failed.\n"
                f"Please authenticate first by running: earthengine authenticate\n"
                f"Error: {str(auth_error)}"
            )
    
    try:
        print(f"Satellite Data Download Starting...")
        print(f"Location: LAT {LAT}, LON {LON}")
        print(f"Farm area: {AREA} degrees radius")
        
        # Define farm area (Rectangle)
        farm = ee.Geometry.Rectangle([
            LON - AREA,
            LAT - AREA,
            LON + AREA,
            LAT + AREA
        ])
        
        # Date range: last 180 days
        end = datetime.now()
        start = end - timedelta(days=180)
        start_date = start.strftime("%Y-%m-%d")
        end_date = end.strftime("%Y-%m-%d")
        
        print(f"Date range: {start_date} to {end_date}")
        print("Querying Sentinel-2 imagery...")
        
        # Get Sentinel-2 imagery
        collection = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(farm)
            .filterDate(start_date, end_date)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 60))
        )
        
        count = collection.size().getInfo()
        print(f"Found {count} satellite images")
        
        if count == 0:
            raise Exception("No satellite images found for your farm location and date range.")
        
        # Get median composite
        print("Creating image composite...")
        image = collection.median()
        
        # Compute NDVI: (NIR - Red) / (NIR + Red) = (B8 - B4) / (B8 + B4)
        ndvi = (
            image
            .normalizedDifference(["B8", "B4"])
            .rename("NDVI")
            .clip(farm)
        )
        
        # Compute NDWI: (Green - NIR) / (Green + NIR) = (B3 - B8) / (B3 + B8)
        ndwi = (
            image
            .normalizedDifference(["B3", "B8"])
            .rename("NDWI")
            .clip(farm)
        )
        
        # Export NDVI
        print(f"Exporting NDVI to {NDVI_FILE}...")
        geemap.ee_export_image(
            ndvi,
            filename=NDVI_FILE,
            region=farm,
            scale=10,
            file_per_band=False
        )
        
        # Export NDWI
        print(f"Exporting NDWI to {NDWI_FILE}...")
        geemap.ee_export_image(
            ndwi,
            filename=NDWI_FILE,
            region=farm,
            scale=10,
            file_per_band=False
        )
        
        print("Satellite data downloaded successfully!")
        return True
        
    except Exception as e:
        raise Exception(f"Satellite download failed: {str(e)}")


def _load_raster(filepath):
    """Load GeoTIFF raster file using rasterio."""
    try:
        import rasterio
    except ImportError:
        raise ImportError("rasterio not installed. Install: pip install rasterio")
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Raster file not found: {filepath}")
    
    with rasterio.open(filepath) as src:
        data = src.read(1).astype(np.float32)
        nodata = src.nodata
        if nodata is not None:
            data[data == nodata] = np.nan
    
    return data


def _build_health_map(ndvi):
    """
    Professional NDVI Health Map
    Keeps compatibility with existing code.
    Returns PIL Image object.
    """

    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from PIL import Image
    import io

    ndvi = np.array(
        ndvi,
        dtype=np.float32
    )

    # No-data mask
    valid_mask = ~np.isnan(ndvi)

    if np.sum(valid_mask) == 0:

        blank = np.zeros(
            (400, 400, 3),
            dtype=np.uint8
        )

        blank[:] = [200, 200, 200]

        return Image.fromarray(
            blank
        )

    # Create figure
    fig = plt.figure(
        figsize=(10, 8),
        dpi=300
    )

    ax = plt.gca()

    # NDVI Heatmap
    img = ax.imshow(
        ndvi,
        cmap="RdYlGn",
        vmin=0,
        vmax=1,
        interpolation="bilinear"
    )

    # Colorbar
    cbar = plt.colorbar(
        img,
        fraction=0.046,
        pad=0.04
    )

    cbar.set_label(
        "NDVI Health Index",
        fontsize=12
    )

    # Statistics
    valid = ndvi[valid_mask]

    mean_ndvi = np.mean(valid)

    health_text = (
        f"Mean NDVI: {mean_ndvi:.2f}"
    )

    plt.text(
        0.02,
        0.97,
        health_text,
        transform=ax.transAxes,
        fontsize=11,
        color="white",
        verticalalignment="top",
        path_effects=[
            pe.withStroke(
                linewidth=3,
                foreground="black"
            )
        ]
    )

    # Title
    plt.title(
        "Satellite Crop Health Map",
        fontsize=16,
        fontweight="bold"
    )

    plt.axis("off")

    plt.tight_layout()

    # Save to memory
    buffer = io.BytesIO()

    plt.savefig(
        buffer,
        format="png",
        bbox_inches="tight",
        dpi=300
    )

    plt.close()

    buffer.seek(0)

    image = Image.open(
        buffer
    )

    return image


def _calculate_percentages(ndvi, ndwi):
    """Calculate health and water percentages from NDVI and NDWI."""
    print("DEBUG: Calculating percentages...")
    ndvi_valid = ndvi[~np.isnan(ndvi)]
    ndwi_valid = ndwi[~np.isnan(ndwi)]
    
    print(f"DEBUG: Valid NDVI pixels: {len(ndvi_valid)}, Valid NDWI pixels: {len(ndwi_valid)}")
    
    if ndvi_valid.size == 0:
        print("ERROR: No valid NDVI data")
        return None
    
    # NDVI Health Categories
    good_pct = float(np.sum(ndvi_valid >= 0.6) / len(ndvi_valid) * 100)
    medium_pct = float(np.sum((ndvi_valid >= 0.3) & (ndvi_valid < 0.6)) / len(ndvi_valid) * 100)
    bad_pct = float(np.sum(ndvi_valid < 0.3) / len(ndvi_valid) * 100)
    
    # NDWI Water Status
    water_good_pct = float(np.sum(ndwi_valid >= 0.3) / len(ndwi_valid) * 100)
    water_low_pct = float(np.sum(ndwi_valid < 0.3) / len(ndwi_valid) * 100)
    
    # Vegetation Density (NDVI ranges)
    dense_pct = float(np.sum(ndvi_valid >= 0.6) / len(ndvi_valid) * 100)
    medium_veg_pct = float(np.sum((ndvi_valid >= 0.3) & (ndvi_valid < 0.6)) / len(ndvi_valid) * 100)
    sparse_pct = float(np.sum(ndvi_valid < 0.3) / len(ndvi_valid) * 100)
    
    # Bare soil (very low NDVI)
    bare_soil_pct = float(np.sum(ndvi_valid < 0.2) / len(ndvi_valid) * 100)
    
    result = {
        "good_pct": round(good_pct, 1),
        "medium_pct": round(medium_pct, 1),
        "bad_pct": round(bad_pct, 1),
        "water_good_pct": round(water_good_pct, 1),
        "water_low_pct": round(water_low_pct, 1),
        "dense_pct": round(dense_pct, 1),
        "medium_veg_pct": round(medium_veg_pct, 1),
        "sparse_pct": round(sparse_pct, 1),
        "bare_soil_pct": round(bare_soil_pct, 1),
    }
    print(f"DEBUG: Percentages calculated: {result}")
    return result


def _generate_bengali_advice(percentages):
    """Generate Bengali agricultural advice based on satellite data."""
    advice_lines = []
    
    if percentages["good_pct"] > 60:
        advice_lines.append("✅ আপনার জমি খুবই সুস্থ এবং সবুজ।")
    elif percentages["good_pct"] > 40:
        advice_lines.append("🟡 আপনার জমির অবস্থা মধ্যম, কিছু উন্নতির প্রয়োজন।")
    else:
        advice_lines.append("⚠️ আপনার জমির স্বাস্থ্য খারাপ, জরুরি পদক্ষেপ প্রয়োজন।")
    
    if percentages["bare_soil_pct"] > 30:
        advice_lines.append("💭 অনেক জায়গা খোলা মাটি রয়েছে - সবুজ সার বা মালচিং করুন।")
    
    if percentages["water_low_pct"] > 50:
        advice_lines.append("💧 জমিতে পানির অভাব আছে - সেচের ব্যবস্থা করুন।")
    elif percentages["water_good_pct"] > 60:
        advice_lines.append("💧 জমির জল সরবরাহ ভালো অবস্থায় আছে।")
    
    if percentages["dense_pct"] > 50:
        advice_lines.append("🌿 ঘন সবুজ গাছপালা - উৎপাদনশীলতা ভালো হওয়ার সম্ভাবনা।")
    
    return "\n".join(advice_lines) if advice_lines else "আপনার জমির অবস্থা বিশ্লেষণ করুন এবং প্রয়োজনীয় পদক্ষেপ নিন।"


def analyze_satellite():
    """
    Main function to analyze satellite data.
    Downloads fresh data from Earth Engine first.
    Returns dict with health map and statistics, or demo data if download fails.
    """
    
    # First priority: Try to download fresh satellite data
    try:
        print("Downloading fresh satellite data from Earth Engine...")
        _download_satellite_data()
        
        if not os.path.exists(NDVI_FILE) or not os.path.exists(NDWI_FILE):
            raise ValueError("Files not generated after download")
        
    except Exception as download_error:
        print(f"Download failed: {str(download_error)}")
        
        # Second priority: Try to load existing cached data
        if os.path.exists(NDVI_FILE) and os.path.exists(NDWI_FILE):
            print("Loading cached satellite data...")
            try:
                ndvi = _load_raster(NDVI_FILE)
                ndwi = _load_raster(NDWI_FILE)
                
                percentages = _calculate_percentages(ndvi, ndwi)
                if percentages is None:
                    raise ValueError("No valid NDVI data")
                
                # Build health map
                health_map_pil = _build_health_map(ndvi)
                health_map_pil.save(HEALTH_MAP_FILE)
                
                advice = _generate_bengali_advice(percentages)
                
                result = {
                    "health_map_png": HEALTH_MAP_FILE,
                    "good_pct": percentages["good_pct"],
                    "medium_pct": percentages["medium_pct"],
                    "bad_pct": percentages["bad_pct"],
                    "water_good_pct": percentages["water_good_pct"],
                    "water_low_pct": percentages["water_low_pct"],
                    "dense_pct": percentages["dense_pct"],
                    "medium_veg_pct": percentages["medium_veg_pct"],
                    "sparse_pct": percentages["sparse_pct"],
                    "bare_soil_pct": percentages["bare_soil_pct"],
                    "advice": advice,
                }
                return result
                
            except Exception as cache_error:
                print(f"Failed to load cached data: {str(cache_error)}")
        
        # Final fallback: Demo data
        print("Using demo data...")
        demo_result = {
            "health_map_png": _create_demo_health_map(),
            "good_pct": 45.0,
            "medium_pct": 35.0,
            "bad_pct": 20.0,
            "water_good_pct": 60.0,
            "water_low_pct": 40.0,
            "dense_pct": 45.0,
            "medium_veg_pct": 35.0,
            "sparse_pct": 20.0,
            "bare_soil_pct": 15.0,
            "advice": """[DEMO MODE] Real satellite data not available.

To enable full satellite analysis:

1. Authenticate with Earth Engine:
   - Open terminal and run: earthengine authenticate
   - Login with your Google account
   - Authorize Earth Engine access

2. Update coordinates (if needed):
   - Edit src/satellite_backend_v2.py
   - Update LAT and LON
   - Adjust AREA

3. Click "Analyze Satellite" again.

For help: https://developers.google.com/earth-engine/guides/auth""",
        }
        return demo_result
    
    # Success: Downloaded fresh data
    try:
        print("DEBUG: Starting fresh data processing...")
        ndvi = _load_raster(NDVI_FILE)
        print("DEBUG: NDVI loaded")
        ndwi = _load_raster(NDWI_FILE)
        print("DEBUG: NDWI loaded")
        
        percentages = _calculate_percentages(ndvi, ndwi)
        print("DEBUG: Percentages calculated")
        if percentages is None:
            raise ValueError("No valid NDVI data")
        
        # Build health map
        print("DEBUG: Building health map...")
        health_map_pil = _build_health_map(ndvi)
        print(f"DEBUG: Health map built, saving to {HEALTH_MAP_FILE}")
        health_map_pil.save(HEALTH_MAP_FILE)
        print("DEBUG: Health map saved")
        
        advice = _generate_bengali_advice(percentages)
        print("DEBUG: Advice generated")
        
        result = {
            "health_map_png": HEALTH_MAP_FILE,
            "good_pct": percentages["good_pct"],
            "medium_pct": percentages["medium_pct"],
            "bad_pct": percentages["bad_pct"],
            "water_good_pct": percentages["water_good_pct"],
            "water_low_pct": percentages["water_low_pct"],
            "dense_pct": percentages["dense_pct"],
            "medium_veg_pct": percentages["medium_veg_pct"],
            "sparse_pct": percentages["sparse_pct"],
            "bare_soil_pct": percentages["bare_soil_pct"],
            "advice": advice,
        }
        print("DEBUG: Result dict created")
        print(f"DEBUG: Final result keys: {list(result.keys())}")
        return result
        
    except Exception as processing_error:
        print(f"ERROR in processing: {str(processing_error)}")
        import traceback
        traceback.print_exc()
        # Return demo data as last resort
        demo_result = {
            "health_map_png": _create_demo_health_map(),
            "good_pct": 45.0,
            "medium_pct": 35.0,
            "bad_pct": 20.0,
            "water_good_pct": 60.0,
            "water_low_pct": 40.0,
            "dense_pct": 45.0,
            "medium_veg_pct": 35.0,
            "sparse_pct": 20.0,
            "bare_soil_pct": 15.0,
            "advice": "Error processing satellite data. Please try again later.",
        }
        return demo_result


if __name__ == "__main__":
    result = analyze_satellite()
    print("\n=== Satellite Analysis Results ===")
    print(f"Good vegetation: {result['good_pct']}%")
    print(f"Medium vegetation: {result['medium_pct']}%")
    print(f"Poor vegetation: {result['bad_pct']}%")
    print(f"Water status good: {result['water_good_pct']}%")
    print(f"Water status low: {result['water_low_pct']}%")
    print(f"\n{result['advice']}")
    print(f"\nHealth map saved: {result['health_map_png']}")
