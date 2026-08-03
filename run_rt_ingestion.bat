@echo off
cd /d C:\Users\TUFBaby\Downloads\bus-delay-prediction\bus-delay-prediction
call ..\venv\Scripts\activate.bat
python src\ingest_gtfs_rt.py