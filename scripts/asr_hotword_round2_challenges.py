import argparse
import asyncio
import json

from modules.asr.evaluation.challenges import LocalQwenClient, generate, local_url, read_patterns
from modules.asr.evaluation.cohort import guarded_path


if __name__ == '__main__':
    main()
