# define pilot bounding box
from src.data.fetch_sentinel import fetch_sentinel2_data, fetch_sentinel1_data
from src.utils import load_config

def main():
    config = load_config("configs/pilot.yaml")

    s2_path = config["paths"]["sentinel2"]
    s1_path = config["paths"]["sentinel1"]

    bbox = config["data"]["tiles"]["SJ91"]

    date_from = config["data"]["dates"]["from"]
    date_to = config["data"]["dates"]["to"]

    # fetch all data required for pilot model
    fetch_sentinel2_data(
        save_path=s2_path,
        bbox=bbox,
        from_date=date_from,
        to_date=date_to,
        max_cloud_coverage=10,
    )

    fetch_sentinel1_data(
        save_path=s1_path,
        bbox=bbox,
        from_date=date_from,
        to_date=date_to,
    )

if __name__ == "__main__":
    main()