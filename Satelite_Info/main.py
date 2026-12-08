import ee
import geemap
import rasterio
import numpy as np
import matplotlib.pyplot as plt

from datetime import datetime, timedelta
import os

from settings import *


# ======================
# EARTH ENGINE
# ======================

PROJECT_ID = "nodal-buckeye-499110-k1"

ee.Initialize(
    project=PROJECT_ID
)

print(
    "Finding satellite image..."
)

# ======================
# FOLDER
# ======================

os.makedirs(
    "result",
    exist_ok=True
)

# ======================
# FARM AREA
# ======================

farm = ee.Geometry.Rectangle(
    [
        LON - AREA,
        LAT - AREA,
        LON + AREA,
        LAT + AREA
    ]
)

# ======================
# DATE RANGE
# ======================

end = datetime.now()

start = end - timedelta(
    days=180
)

start_date = start.strftime(
    "%Y-%m-%d"
)

end_date = end.strftime(
    "%Y-%m-%d"
)

print(
    "Date:",
    start_date,
    "to",
    end_date
)

# ======================
# SENTINEL 2
# ======================

collection = (
    ee.ImageCollection(
        "COPERNICUS/S2_SR_HARMONIZED"
    )
    .filterBounds(
        farm
    )
    .filterDate(
        start_date,
        end_date
    )
    .filter(
        ee.Filter.lt(
            "CLOUDY_PIXEL_PERCENTAGE",
            60
        )
    )
)

count = collection.size().getInfo()

print(
    "Images found:",
    count
)

if count == 0:

    print(
        "No image found"
    )

    exit()

# ======================
# IMAGE
# ======================

image = collection.median()

# ======================
# NDVI
# ======================

ndvi = (
    image
    .normalizedDifference(
        [
            "B8",
            "B4"
        ]
    )
    .rename(
        "NDVI"
    )
    .clip(
        farm
    )
)

# ======================
# NDWI
# ======================

ndwi = (
    image
    .normalizedDifference(
        [
            "B3",
            "B8"
        ]
    )
    .rename(
        "NDWI"
    )
    .clip(
        farm
    )
)

# ======================
# DOWNLOAD NDVI
# ======================

ndvi_file = (
    "result/farm_ndvi.tif"
)

geemap.ee_export_image(
    ndvi,
    filename=ndvi_file,
    region=farm,
    scale=10,
    file_per_band=False
)

print(
    "NDVI saved"
)

# ======================
# DOWNLOAD NDWI
# ======================

ndwi_file = (
    "result/farm_ndwi.tif"
)

geemap.ee_export_image(
    ndwi,
    filename=ndwi_file,
    region=farm,
    scale=10,
    file_per_band=False
)

print(
    "NDWI saved"
)

# ======================
# LOAD NDVI
# ======================

ndvi_img = rasterio.open(
    ndvi_file
)

ndvi_raw = ndvi_img.read(1)

ndvi_data = ndvi_raw[
    ~np.isnan(ndvi_raw)
]

total = ndvi_data.size

# ======================
# HEALTH ANALYSIS
# ======================

good = np.sum(
    ndvi_data >= 0.6
)

medium = np.sum(
    (ndvi_data >= 0.3)
    &
    (ndvi_data < 0.6)
)

bad = np.sum(
    ndvi_data < 0.3
)

good_p = (
    good /
    total
) * 100

medium_p = (
    medium /
    total
) * 100

bad_p = (
    bad /
    total
) * 100

# ======================
# VEGETATION DENSITY
# ======================

dense = np.sum(
    ndvi_data > 0.6
)

medium_veg = np.sum(
    (ndvi_data > 0.3)
    &
    (ndvi_data <= 0.6)
)

sparse = np.sum(
    ndvi_data <= 0.3
)

dense_p = (
    dense /
    total
) * 100

medium_veg_p = (
    medium_veg /
    total
) * 100

sparse_p = (
    sparse /
    total
) * 100

# ======================
# BARE SOIL
# ======================

bare_soil = np.sum(
    ndvi_data < 0.15
)

bare_soil_p = (
    bare_soil /
    total
) * 100

# ======================
# LOAD NDWI
# ======================

ndwi_img = rasterio.open(
    ndwi_file
)

ndwi_raw = ndwi_img.read(1)

ndwi_data = ndwi_raw[
    ~np.isnan(ndwi_raw)
]

water_total = ndwi_data.size

# ======================
# WATER ANALYSIS
# ======================

water_good = np.sum(
    ndwi_data > 0.2
)

water_low = np.sum(
    ndwi_data <= 0.2
)

water_good_p = (
    water_good /
    water_total
) * 100

water_low_p = (
    water_low /
    water_total
) * 100

# ======================
# REPORT
# ======================

print(
"""
========================

🌱 FARM REPORT

========================
"""
)

print(
f"""
🌱 HEALTH

✅ Good:
{good_p:.2f} %

⚠️ Medium:
{medium_p:.2f} %

❗ Problem:
{bad_p:.2f} %

------------------------

💧 WATER STATUS

Adequate:
{water_good_p:.2f} %

Low Water:
{water_low_p:.2f} %

------------------------

🌿 VEGETATION DENSITY

Dense:
{dense_p:.2f} %

Medium:
{medium_veg_p:.2f} %

Sparse:
{sparse_p:.2f} %

------------------------

🏜 BARE SOIL

{bare_soil_p:.2f} %

"""
)

# ======================
# ADVICE
# ======================

print(
"\n===== ADVICE =====\n"
)

if bad_p > 30:

    print(
        "❗ ফসলের স্বাস্থ্য খারাপ।"
    )

elif bad_p > 10:

    print(
        "⚠️ কিছু অংশ পরীক্ষা করুন।"
    )

else:

    print(
        "✅ স্বাস্থ্য মোটামুটি ভালো।"
    )

if water_low_p > 40:

    print(
        "💧 পানির ঘাটতির সম্ভাবনা আছে।"
    )

elif water_low_p > 20:

    print(
        "💧 কিছু অংশে পানি কম।"
    )

else:

    print(
        "💧 পানির অবস্থা ভালো।"
    )

if bare_soil_p > 20:

    print(
        "🏜 খালি মাটির পরিমাণ বেশি।"
    )

else:

    print(
        "🌱 বেশিরভাগ এলাকা আচ্ছাদিত।"
    )

