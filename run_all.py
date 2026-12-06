"""
run_all.py
Runs the whole pipeline in order: clean -> EDA -> train -> evaluate.
Run:  python run_all.py
Then: streamlit run app.py
"""
import subprocess
import sys

STEPS = ["src/prepare_data.py", "src/eda.py", "src/train.py", "src/evaluate.py"]

for step in STEPS:
    print(f"\n{'=' * 60}\nRunning {step}\n{'=' * 60}")
    result = subprocess.run([sys.executable, step])
    if result.returncode != 0:
        sys.exit(f"Stopped: {step} failed.")
print("\nAll steps finished. Start the demo with:  streamlit run app.py")
