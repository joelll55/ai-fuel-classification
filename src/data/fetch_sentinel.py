from pathlib import Path

from oauthlib.oauth2 import BackendApplicationClient
from requests_oauthlib import OAuth2Session
import os
from dotenv import load_dotenv

load_dotenv()

CLIENT_SECRET = os.getenv("S2_CLIENT_SECRET")
CLIENT_ID = os.getenv("S2_CLIENT_ID")

if not CLIENT_ID or not CLIENT_SECRET:
    raise ValueError("Missing S2_CLIENT_ID or S2_CLIENT_SECRET in environment.")

EVALSCRIPT_S1 = """
//VERSION=3
function setup() {
  return {
    input: [{
      bands: ["VV", "VH"]
    }],
    output: {
      bands: 2,
      sampleType: "FLOAT32"
    }
  };
}
function toDb(value) {
    return 10 * Math.log(Math.max(value, 1e-6)) / Math.LN10;
}
function evaluatePixel(sample) {
    return [toDb(sample.VV), toDb(sample.VH)];
}
"""

EVALSCRIPT_S2 = """
//VERSION=3
function setup() {
  return {
    input: [{
      bands: ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"],
      units: "REFLECTANCE"
    }],
    output: {
      bands: 10,
      sampleType: "FLOAT32"
    }
  };
}

function evaluatePixel(sample) {
  return [
    sample.B02, sample.B03, sample.B04, sample.B05, sample.B06,
    sample.B07, sample.B08, sample.B8A, sample.B11, sample.B12
  ];
}
"""

def get_oath_session() -> OAuth2Session:
    """
    Create an OAuth2 session for authenticating with the Copernicus Data Space API.

    Returns:
    - OAuth2Session object
    """
    client = BackendApplicationClient(client_id=CLIENT_ID)
    oauth = OAuth2Session(client=client)

    # get an authentication token
    token = oauth.fetch_token(
        token_url='https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token',
        client_secret=CLIENT_SECRET,
        include_client_id=True
    )
    
    return oauth

def _run_request(request_payload: dict, save_path: str) -> None:
    """
    Send a POST request to the Copernicus Data Space API and save the response as a GeoTIFF.

    Parameters:
    - request_payload: dict, the payload for the POST request
    - save_path: str, path to save the GeoTIFF file
    """
    oauth = get_oath_session()
    
    # send POST request and write the raw GeoTIFF bytes straight to disk
    response = oauth.post("https://sh.dataspace.copernicus.eu/api/v1/process", json=request_payload)
    response.raise_for_status()  # ensure we raise an error for bad responses

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)  # ensure the directory exists
    save_path.write_bytes(response.content)  # write the response content to the file

    print(f"Successfully fetched Sentinel-2 imagery and saved to {save_path}")
    

def fetch_sentinel2_data(save_path, bbox, from_date, to_date, max_cloud_coverage=10):
    """
    Fetch Sentinel-2 imagery from Copernicus Data Space and save as GeoTIFF.

    Parameters:
    - save_path: str, path to save the GeoTIFF file
    - bbox: list of float, bounding box [minX, minY, maxX, maxY] in EPSG:27700
    - from_date: str, start date in ISO format (YYYY-MM-DD)
    - to_date: str, end date in ISO format (YYYY-MM-DD)
    - max_cloud_coverage: int, maximum cloud coverage percentage
    """

    # from: https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/UserGuides/BeginnersGuide.html#python
    # set up credentials
    client = BackendApplicationClient(client_id=CLIENT_ID)
    oauth = OAuth2Session(client=client)

    # get an authentication token
    token = oauth.fetch_token(
        token_url='https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token',
        client_secret=CLIENT_SECRET,
        include_client_id=True
    )

    request_payload = {
        "input": {
            "bounds": {
                "bbox": bbox,
                "properties": {"crs": "http://www.opengis.net/def/crs/EPSG/0/27700"},
            },
            "data": [
                {
                    "type": "sentinel-2-l2a",
                    "dataFilter": {
                        "timeRange": {
                            "from": f"{from_date}T00:00:00Z",
                            "to": f"{to_date}T23:59:59Z",
                        },
                        "mosaickingOrder": "leastCC",
                        "maxCloudCoverage": max_cloud_coverage,
                    },
                }
            ],
        },
        "output": {
            "width": 1000,
            "height": 1000,
            "responses": [
                {
                    "identifier": "default",
                    "format": {"type": "image/tiff"},
                }
            ],
        },
        "evalscript": EVALSCRIPT_S2,
    }

    _run_request(request_payload, save_path)


def fetch_sentinel1_data(save_path, bbox, from_date, to_date):
    """
    Fetch Sentinel-1 imagery from Copernicus Data Space and save as GeoTIFF.

    Parameters:
    - save_path: str, path to save the GeoTIFF file
    - bbox: list of float, bounding box [minX, minY, maxX, maxY] in EPSG:27700
    - from_date: str, start date in ISO format (YYYY-MM-DD)
    - to_date: str, end date in ISO format (YYYY-MM-DD)
    """

    request_payload = {
        "input": {
            "bounds": {
                "bbox": bbox,
                "properties": {"crs": "http://www.opengis.net/def/crs/EPSG/0/27700"},
            },
            "data": [
                {
                    "type": "sentinel-1-grd",
                    "dataFilter": {
                        "timeRange": {
                            "from": f"{from_date}T00:00:00Z",
                            "to": f"{to_date}T23:59:59Z",
                        },
                        "acquisitionMode": "IW",
                        "polarization": "DV",
                        "processing": {
                            "orthorectify": True,
                            "backscatterCoeff": "GAMMA0_TERRAIN",
                        },
                    },
                }
            ],
        },
        "output": {
            "width": 1000,
            "height": 1000,
            "responses": [
                {
                    "identifier": "default",
                    "format": {"type": "image/tiff"},
                }
            ],
        },
        "evalscript": EVALSCRIPT_S1,
    }

    _run_request(request_payload, save_path)

    
