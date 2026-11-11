import argparse
import asyncio
import json

from modules.asr.evaluation.challenges import (LocalQwenClient, PROMPT_PROFILES, generate,
                                             local_url, prompt_profile_spec, read_patterns)
from modules.asr.evaluation.cohort import guarded_path


if __name__ == '__main__':
    main()
