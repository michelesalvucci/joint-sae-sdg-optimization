import sys
from pathlib import Path

# Runs before any test module here is imported, regardless of pytest's invocation cwd.
_TEST_SAE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_TEST_SAE_DIR))
sys.path.insert(0, str(_TEST_SAE_DIR.parents[1] / "src" / "sae"))
