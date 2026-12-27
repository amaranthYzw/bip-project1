"""Shared dataset paths. Set BIP_IMAGE_DIR and BIP_ANNOTATION_DIR."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data"
IMAGE_DIR = Path(os.environ.get("BIP_IMAGE_DIR", str(DATA_ROOT / "Tissue Images"))).expanduser()
ANNOTATION_DIR = Path(os.environ.get("BIP_ANNOTATION_DIR", str(DATA_ROOT / "Annotations"))).expanduser()
