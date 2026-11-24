import rasterio
from pathlib import Path

def get_main_profile(raster_path):
    """
    Define the main 10m SENTINEL-2 grid.

    Parameters:
    raster_path (str): Path to the raster file.

    Returns:
    tuple: A tuple containing the main profile of the raster and its bounds.
    """
    with rasterio.open(raster_path) as src:
        return src.profile.copy(), src.bounds
    
def align_raster_to_main():
    """
    Align any raster to the main 10m SENTINEL-2 grid.

    Returns:
    None
    """
    # Implementation for aligning raster to the main grid goes here
    pass

def build_dataset(
        sentinel_2_summer_path,
):
    """
    Main function building the input feature stack (X) and stageb 1 ground-truth labels (y) for the model.

    Returns:
    None
    """
    # Implementation for building the dataset goes here
    main_profile, main_bounds = get_main_profile(sentinel_2_summer_path)
    # height, width = main_profile['height'], main_profile['width']