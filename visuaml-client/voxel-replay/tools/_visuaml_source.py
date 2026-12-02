
"""Select the library in this checkout when invoking repository tools directly."""
from pathlib import Path
import sys

BACKEND = Path(__file__).resolve().parents[2] / "backend"
sys.path.insert(0, str(BACKEND))
