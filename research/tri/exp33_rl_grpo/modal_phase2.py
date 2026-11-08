import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
TRI = HERE.parent


BASE = "unsloth/Qwen3.5-4B"


if __name__ == "__main__":
    if sys.argv[1] == "--run":
        main(sys.argv[2])
