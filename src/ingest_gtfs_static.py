"""
Step 1: Ingest scheduled (static) GTFS timetable data from BODS.

IMPORTANT: BODS's per-dataset downloads (by dataset ID) are TransXChange
XML, NOT GTFS - despite what the dataset search page implies. The actual
GTFS files (stops.txt, routes.txt, trips.txt, stop_times.txt) are only
available as a single BULK NATIONAL download covering all of England.

So the strategy here is:
  1. Download the one national bulk GTFS zip (large - can take a while).
  2. Load it into Spark.
  3. Filter down to just Greater Manchester using agency.txt, matching on
     "Transport for Greater Manchester" (the Bee Network publisher).

This is worth stating explicitly in your report's "Data Sources" /
"Challenges Encountered" section - it's a genuine, citable data-engineering
decision (BODS docs: GTFS is "a processed output... made available... for
those who wish to consume it" as a single national product, not per-dataset).

Docs: https://data.bus-data.dft.gov.uk/guidance/requirements/?section=dataformats
Bulk download: https://data.bus-data.dft.gov.uk/timetable/download/gtfs-file/all/
"""
import os
import zipfile
import requests
from pathlib import Path
from dotenv import load_dotenv
from pyspark.sql import functions as F

from spark_utils import get_spark_session, show_partition_info

load_dotenv()

API_KEY = os.getenv("BODS_API_KEY")

NATIONAL_GTFS_URL = "https://data.bus-data.dft.gov.uk/timetable/download/gtfs-file/all/"

# Agency name(s) to filter down to Greater Manchester / Bee Network.
# If TfGM ever renames, check agency.txt's agency_name column after a first
# run and adjust this list.
TARGET_AGENCY_KEYWORDS = ["Transport for Greater Manchester", "Bee Network"]

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "gtfs_static"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"


def download_national_gtfs():
    out_path = RAW_DIR / "national_gtfs.zip"
    if out_path.exists():
        print(f"Already downloaded: {out_path} ({out_path.stat().st_size / 1e6:.1f} MB) - skipping download.")
        return out_path

    print("Downloading national GTFS bulk file (this can take several minutes)...")
    params = {"api_key": API_KEY} if API_KEY else {}
    with requests.get(NATIONAL_GTFS_URL, params=params, timeout=600, stream=True) as r:
        r.raise_for_status()
        total = 0
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
                total += len(chunk)
                print("\r  " + str(round(total / 1e6, 1)) + " MB downloaded", end="")
    print("\nSaved to " + str(out_path))
    return out_path


def extract_gtfs(zip_path):
    extract_to = RAW_DIR / "national_gtfs"
    if extract_to.exists() and any(extract_to.iterdir()):
        print("Already extracted at " + str(extract_to) + " - skipping extraction.")
        return extract_to
    print("Extracting...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(extract_to)
    return extract_to


def load_and_filter_gtfs(gtfs_dir):
    spark = get_spark_session()

    agency = spark.read.csv(str(gtfs_dir / "agency.txt"), header=True, inferSchema=True)
    routes = spark.read.csv(str(gtfs_dir / "routes.txt"), header=True, inferSchema=True)
    trips = spark.read.csv(str(gtfs_dir / "trips.txt"), header=True, inferSchema=True)
    stop_times = spark.read.csv(str(gtfs_dir / "stop_times.txt"), header=True, inferSchema=True)
    stops = spark.read.csv(str(gtfs_dir / "stops.txt"), header=True, inferSchema=True)

    keyword_filter = None
    for kw in TARGET_AGENCY_KEYWORDS:
        cond = F.col("agency_name").contains(kw)
        keyword_filter = cond if keyword_filter is None else (keyword_filter | cond)

    gm_agency = agency.filter(keyword_filter)
    print("Matched agencies:")
    gm_agency.select("agency_id", "agency_name").show(truncate=False)

    agency_ids = [row.agency_id for row in gm_agency.select("agency_id").distinct().collect()]
    if not agency_ids:
        raise SystemExit(
            "No agencies matched TARGET_AGENCY_KEYWORDS. Open "
            + str(gtfs_dir / "agency.txt")
            + " and check the exact agency_name spelling, then update TARGET_AGENCY_KEYWORDS."
        )

    gm_routes = routes.filter(F.col("agency_id").isin(agency_ids))
    gm_trips = trips.join(gm_routes.select("route_id"), on="route_id", how="inner")
    gm_stop_times = stop_times.join(gm_trips.select("trip_id"), on="trip_id", how="inner")

    gm_stop_times = gm_stop_times.repartition(8)
    gm_stop_times.cache()

    show_partition_info(gm_stop_times, "stop_times (Greater Manchester, scheduled)")

    return spark, {
        "agency": gm_agency, "routes": gm_routes, "trips": gm_trips,
        "stop_times": gm_stop_times, "stops": stops,
    }


if __name__ == "__main__":
    zip_path = download_national_gtfs()
    gtfs_dir = extract_gtfs(zip_path)

    spark, tables = load_and_filter_gtfs(gtfs_dir)
    tables["stop_times"].show(5)

    tables["stop_times"].write.mode("overwrite").parquet(str(PROCESSED_DIR / "stop_times_scheduled"))
    tables["trips"].write.mode("overwrite").parquet(str(PROCESSED_DIR / "trips_scheduled"))
    tables["routes"].write.mode("overwrite").parquet(str(PROCESSED_DIR / "routes_scheduled"))

    print("Done. Wrote Greater Manchester scheduled data -> data/processed/")
input("Press Enter to exit (open http://localhost:4040 now to screenshot the Spark UI)...")