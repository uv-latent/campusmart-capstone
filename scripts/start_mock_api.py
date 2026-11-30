"""Start the local mock REST API (no external network data)."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.api.mock_api import run_server

if __name__ == "__main__":
    cfg = load_config()
    run_server(cfg["api"]["host"], int(cfg["api"]["port"]))
