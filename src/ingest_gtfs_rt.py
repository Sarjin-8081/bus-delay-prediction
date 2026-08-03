"""
Step 2: Poll real-time GTFS-RT vehicle position data from BODS.

CORRECTED ENDPOINT: the BODS bulk GTFS-RT download is
https://data.bus-data.dft.gov.uk/avl/download/gtfsrt - this returns a ZIP
file containing the protobuf snapshot, and does not require an API key.

This is your main volume driver for the 100,000-record Big Data Scale
Requirement. Run this on a schedule (Task Scheduler, cron, or a simple
while-loop with sleep) over several days to accumulate enough records -
BODS refreshes this snapshot roughly every 10-30 seconds.

Each poll is saved as its own timestamped .pb file so nothing is
overwritten; build_features.py later reads and unions all of them in Spark.
"""
import io
import time
import zipfile
from datetime import datetime, UTC
from pathlib import Path

import requests

GTFS_RT_URL = "https://data.bus-data.dft.gov.uk/avl/download/gtfsrt"

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "gtfs_rt"
RAW_DIR.mkdir(parents=True, exist_ok=True)

POLL_INTERVAL_SECONDS = 60


def poll_once():
    resp = requests.get(GTFS_RT_URL, timeout=60)
    if resp.status_code != 200:
        print("Poll failed: HTTP " + str(resp.status_code))
        return None

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    try:
        with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
            names = z.namelist()
            pb_name = next((n for n in names if n.endswith(".bin") or n.endswith(".pb")), names[0])
            pb_bytes = z.read(pb_name)
    except zipfile.BadZipFile:
        pb_bytes = resp.content

    out_path = RAW_DIR / ("vehicle_positions_" + timestamp + ".pb")
    with open(out_path, "wb") as f:
        f.write(pb_bytes)

    print("Saved snapshot -> " + out_path.name + " (" + str(len(pb_bytes)) + " bytes)")
    return out_path


def run_polling_loop(duration_minutes=None):
    start = time.time()
    while True:
        poll_once()
        if duration_minutes and (time.time() - start) > duration_minutes * 60:
            break
        time.sleep(POLL_INTERVAL_SECONDS)


if __name__ == "__main__":
    run_polling_loop()