# define pilot bounding box
from src.data.fetch_sentinel import fetch_sentinel2_data, fetch_sentinel1_data


SJ91_BOX = [390000, 310000, 400000, 320000]  # [minX, minY, maxX, maxY] in EPSG:27700

# summer 2023 window (aligned with UKCEH Land Cover Map 2023)
FROM_DATE = "2023-05-01"
TO_DATE = "2023-09-30"

# fetch all data required for pilot model
fetch_sentinel2_data(
    save_path="data/raw/sj91_s2_2023.tif",
    bbox=SJ91_BOX,
    from_date=FROM_DATE,
    to_date=TO_DATE,
    max_cloud_coverage=10,
)

fetch_sentinel1_data(
    save_path="data/raw/sj91_s1_2023.tif",
    bbox=SJ91_BOX,
    from_date=FROM_DATE,
    to_date=TO_DATE,
)

