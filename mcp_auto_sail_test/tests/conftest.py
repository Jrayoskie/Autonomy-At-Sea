"""Shared pytest setup: make the project's code importable from the tests."""

# conftest.py is a special file name. pytest is gonna run it automatically
# any test in this folder. it is the place for the shared setup

# the problem it solves: import yolo_detection only works if Python
# knows how to look in src/. the server gets away with it because
# it runs from src/ but the tests are in a different folder

import sys
from pathlib import Path

# Path(__file__).resolve().parent.parent:__file__ is this file's 
# own location, and .parent goes up one folder each time:
# tests/, then mcp_auto_sail_test/. Building paths from
# the file's own location means the tests work no matter which
# folder you run pytest from
MCP_DIR = Path(__file__).resolve().parent.parent   # mcp_auto_sail_test/
REPO_ROOT = MCP_DIR.parent                          # Autonomy-At-Sea/

# The server code lives in src/ (yolo_detection.py, vision.py, ...)
sys.path.insert(0, str(MCP_DIR / "src"))
# The COLREGS status module is the "perception" package inside LLM-Maritime-Autonomy
sys.path.insert(0, str(REPO_ROOT / "LLM-Maritime-Autonomy"))