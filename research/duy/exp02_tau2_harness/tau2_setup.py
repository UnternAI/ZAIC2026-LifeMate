import os
import sys
import tempfile

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("TAU2_DATA_DIR", tempfile.gettempdir())

from loguru import logger

logger.remove()

logger.add(sys.stderr, level="ERROR", filter=lambda r: "isn't mapped yet" not in r["message"])
