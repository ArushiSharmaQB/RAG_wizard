import subprocess
import sys

# Change "data" to any folder or zip you want
INPUT_PATH = "data"

print("🔄 Running ingestion...")
subprocess.run([sys.executable, "ingest.py", "--input", INPUT_PATH, "--clean"], check=True)

print("🚀 Starting server...")
subprocess.run([sys.executable, "-m", "uvicorn", "app.serve:app", "--port", "8000"])