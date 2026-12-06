import yaml
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def load_config(path=None):
    return yaml.safe_load(open(path or ROOT / "configs" / "default.yaml"))
