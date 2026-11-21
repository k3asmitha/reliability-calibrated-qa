import sys
from pathlib import Path

# make `llm` and `person_a_finqa` importable no matter where pytest is launched from
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
