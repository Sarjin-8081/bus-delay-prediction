# Real-Time Bus Delay Prediction Platform

Predictive analytics pipeline built on UK Bus Open Data Service (BODS) data,
using PySpark for large-scale processing and ML for delay prediction.

**Module:** ST5011CEM Big Data Programming Project
**Stakeholder:** Bus Operator / Transport Authority

## Project Goal
Predict bus delay (in minutes) at stop-level using scheduled timetable data (GTFS)
joined against real-time vehicle position data (GTFS-RT / SIRI-VM).

## Architecture

```
BODS API (GTFS static + GTFS-RT)
        |
        v
  Raw data lake (data/raw)  --  JSON/XML/CSV, partitioned by date
        |
        v
  PySpark ingestion & cleaning (src/ingest_*.py)
        |
        v
  PySpark join: scheduled vs actual -> delay_minutes (src/build_features.py)
        |
        v
  Processed dataset (data/processed) -- Parquet, partitioned
        |
        v
  PySpark MLlib: Linear Regression / Random Forest / GBT (src/train_models.py)
        |
        v
  Model comparison + metrics (RMSE, MAE, R^2)
        |
        v
  Streamlit dashboard (src/dashboard.py)
```

## Setup

### 1. Prerequisites
- Python 3.10+
- Java 11 (required for Spark) - check with `java -version`
- ~5GB free disk space for a 3-month single-region dataset

### 2. Get BODS API access
1. Register at https://data.bus-data.dft.gov.uk/account/signup/
2. Once logged in, get your API key from "My account" -> "Account settings"
3. Copy `.env.example` to `.env` and paste your key in

### Data scope: Greater Manchester (Bee Network)
This project targets the six "Bee Network" timetable datasets published by
Transport for Greater Manchester (TfGM) — the franchised operator covering
the core GM bus network. These were selected over other Greater-Manchester-
tagged results (e.g. Stagecoach Cumbria, Warrington's Own Buses) because
they're a single coherent, actively-maintained network rather than
neighbouring-county operators loosely tagged to the same area.

| Dataset ID | Name |
|---|---|
| 17472 | Bee Network BNML |
| 14928 | Bee Network BNSM |
| 12769 | Bee Network BNGN |
| 12739 | Bee Network BNDB |
| 14241 | Bee Network BNFM |
| 16596 | Bee Network BNVB |

These IDs are hard-coded in `src/ingest_gtfs_static.py` (`DATASET_IDS`).
For the real-time feed (`ingest_gtfs_rt.py`), BODS's GTFS-RT endpoint
covers all published operators nationally — no per-dataset filtering is
needed there; delay computation is scoped to Manchester automatically
once it's joined against the Bee Network scheduled trips.

### 3. Install dependencies
```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 4. Verify Spark works
```bash
python -c "from pyspark.sql import SparkSession; SparkSession.builder.appName('test').getOrCreate().range(5).show()"
```
If this prints a table of numbers 0-4, you're set. If you get a Java error,
your `JAVA_HOME` isn't pointing at a JDK — see Troubleshooting below.

### 5. Run the pipeline (in order)
```bash
python src/ingest_gtfs_static.py      # downloads scheduled timetable
python src/ingest_gtfs_rt.py          # polls live positions (run this repeatedly/on a schedule)
python src/build_features.py          # joins static + RT, computes delay_minutes
python src/train_models.py            # trains & compares 3 models
streamlit run src/dashboard.py        # launches the dashboard
```

## Data Scale Strategy
GTFS-RT polls are the main volume driver. Polling one region every 60 seconds
for a week easily produces 100k+ vehicle-position records. Extend the polling
window (Big Data Scale Requirement, option 2 in the brief) if you need more.

## Troubleshooting
- **`JAVA_HOME` not set**: install a JDK (`sudo apt install openjdk-11-jdk` on
  Ubuntu, or download from Adoptium for Windows/Mac), then set `JAVA_HOME` to
  its install path.
- **BODS API 429 (rate limited)**: BODS enforces a rate limit; add a `time.sleep()`
  between requests (already included in the ingestion scripts).
- **Spark `OutOfMemoryError` on a laptop**: lower `spark.driver.memory` in
  `config/spark_config.yaml`, or work on a smaller date range first.

## Repository Structure
```
bus-delay-prediction/
├── README.md
├── requirements.txt
├── .env.example
├── config/
│   └── spark_config.yaml       # SparkSession settings (documented per brief requirement)
├── src/
│   ├── spark_utils.py          # shared SparkSession builder
│   ├── ingest_gtfs_static.py   # scheduled timetable ingestion
│   ├── ingest_gtfs_rt.py       # live position polling
│   ├── build_features.py       # join + delay computation + feature engineering
│   ├── train_models.py         # 3-model comparison (MLlib)
│   └── dashboard.py            # Streamlit dashboard
├── data/
│   ├── raw/                    # untouched downloads
│   └── processed/              # cleaned Parquet output
├── models/                     # saved trained models
├── notebooks/                  # EDA notebooks (Spark UI screenshots go here)
└── docs/                       # architecture diagram, DB schema, etc.
```
