from oauthlib.oauth2 import BackendApplicationClient
from requests_oauthlib import OAuth2Session
# from PIL import Image
# import io
# import numpy as np
# import matplotlib.pyplot as plt
import os
from dotenv import load_dotenv

load_dotenv()

CLIENT_SECRET = os.getenv("CLIENT_SECRET")
CLIENT_ID = os.getenv("CLIENT_ID")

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

request_payload = {
    "input": {
        "bounds": {
            # Example 10km x 10km tile in British National Grid
            "bbox": [410000, 380000, 420000, 390000],
            "properties": {"crs": "http://www.opengis.net/def/crs/EPSG/0/27700"},
        },
        "data": [
            {
                "type": "sentinel-2-l2a",
                "dataFilter": {
                    "timeRange": {
                        # placeholder dates for testing until I have researched optimal dates for summer imagery
                        "from": "2025-07-01T00:00:00Z",
                        "to": "2025-07-31T23:59:59Z",
                    },
                    "mosaickingOrder": "leastCC",
                    "maxCloudCoverage": 20,
                },
            }
        ],
    },
    "output": {
        "width": 1000,   # 10,000m / 10m = 1000 px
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
response.raise_for_status()

print(response.ok)  # should print True if the request was successful

with open("data/raw/s2_summer.tif", "wb") as f:
    f.write(response.content)