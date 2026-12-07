# define pilot bounding box
from src.data.fetch_sentinel import fetch_sentinel2_data, fetch_sentinel1_data
from src.utils import load_config


def main():
    # hardcode which config files to use for pilot downloading data
    s2_only_config = load_config("configs/pilot_s2_only.yaml")
    multimodal_config = load_config("configs/pilot_multimodal.yaml")

    s2_only_bbox = s2_only_config["data"]["tiles"]["SJ91"]
    multimodal_bbox = multimodal_config["data"]["tiles"]["SJ91"]

    s2_only_from = s2_only_config["data"]["dates"]["from"]
    s2_only_to = s2_only_config["data"]["dates"]["to"]
    multimodal_from = multimodal_config["data"]["dates"]["from"]
    multimodal_to = multimodal_config["data"]["dates"]["to"]

    # ensure bounding boxes are consistent between the two configs
    if (s2_only_bbox != multimodal_bbox):
        raise ValueError("SJ91 bounding box mismatch between s2_only and multimodal configs")

    if (s2_only_from != multimodal_from or
        s2_only_to != multimodal_to):
        raise ValueError("Date range mismatch between s2_only and multimodal configs")

    # fetch all data required for pilot model
    fetch_sentinel2_data(
        save_path="data/raw/sj91_s2_2023.tif",
        bbox=multimodal_bbox,
        from_date=multimodal_from,
        to_date=multimodal_to,
        max_cloud_coverage=10,
    )

    fetch_sentinel1_data(
        save_path="data/raw/sj91_s1_2023.tif",
        bbox=multimodal_bbox,
        from_date=multimodal_from,
        to_date=multimodal_to,
    )

if __name__ == "__main__":
    main()