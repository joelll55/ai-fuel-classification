from oauthlib.oauth2 import BackendApplicationClient
from requests_oauthlib import OAuth2Session
import os
from dotenv import load_dotenv

load_dotenv()

CLIENT_SECRET = os.getenv("S2_CLIENT_SECRET")
CLIENT_ID = os.getenv("S2_CLIENT_ID")

if not CLIENT_ID or not CLIENT_SECRET:
    raise ValueError("Missing S2_CLIENT_ID or S2_CLIENT_SECRET in environment.")


evalscript_s2 = """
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

def fetch_sentinel_data(save_path, bbox, from_date, to_date, max_cloud_coverage=20):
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
        "evalscript": evalscript_s2,
    }

    # Send POST request and write the raw GeoTIFF bytes straight to disk
    response = oauth.post("https://sh.dataspace.copernicus.eu/api/v1/process", json=request_payload)
    response.raise_for_status() # ensure we raise an error for bad responses
        
    with open(save_path, "wb") as f:
        f.write(response.content)

    print(f"Successfully fetched Sentinel-2 imagery and saved to {save_path}")
