from pathlib import Path
import yaml

# Util function for loading a yaml configuration file.
def load_config(path: str | Path) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)