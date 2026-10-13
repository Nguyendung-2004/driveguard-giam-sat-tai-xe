import os
import sys
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = EDGE_ROOT.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "2")

__version__ = "1.0.0"
