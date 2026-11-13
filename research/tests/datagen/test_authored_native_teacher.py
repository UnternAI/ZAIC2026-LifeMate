import asyncio
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from modules.datagen.agents.native import solver_prompt, speech_prompt
from modules.datagen.agents.prompts.router import route_v75pkg, v75pkg_hint, with_speech
from modules.datagen.runtime.configuration import load_config
from modules.datagen.runtime.episode.backends import TeacherBackend
from modules.datagen.runtime.episode.blind import teacher_messages
from modules.datagen.runtime.providers.codec import ToolNameCodec
from tests.datagen.test_solver_rules_english import capture, RULES_V2US, TOOLS


def test_blind_renderer_does_not_import_scoring_side_modules():
    from modules.datagen.agents.native import blind_import_violations
    assert blind_import_violations() == []
