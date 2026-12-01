"""Root entrypoint for Streamlit Community Cloud deployment."""

from pathlib import Path
import runpy


APP_FILE = Path(__file__).resolve().parent / "Waste_Analysis_Computer_Vision-main" / "app.py"
runpy.run_path(str(APP_FILE), run_name="__main__")
