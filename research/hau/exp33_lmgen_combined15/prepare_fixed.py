import hashlib
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]

PATCH = Path(__file__).with_name('fixes.patch')


if __name__ == '__main__':
    print(prepare())
