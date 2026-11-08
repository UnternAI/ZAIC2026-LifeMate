import os
import sys
from pathlib import Path


SRC = Path(__file__).resolve().parents[1] / "src"


N_GPU = int(GPU.split(":")[1]) if ":" in GPU else 1
