import asyncio
from dataclasses import dataclass
from types import SimpleNamespace
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest

import modules.datagen.runtime.thinking as thinking


def test_efficient_composition_opts_in_to_read_review_and_completion_format_repair():
    import modules.datagen.runtime.thinking as backend

    teacher, completion, lookup = object(), object(), object()
    options = []

    def completion_factory(actual, record, **kwargs):
        assert actual is teacher
        options.append(("completion", kwargs["efficient"]))
        return completion

    def lookup_factory(actual, configured_teacher, tools, record, **kwargs):
        assert actual is completion and configured_teacher is teacher
        options.append(("lookup", kwargs["review_read_probes"]))
        return lookup

    with (
        patch.object(backend, "completion_backend", completion_factory),
        patch.object(backend, "lookup_backend", lookup_factory),
    ):
        result = backend.build_thinking_backend(
            teacher,
            tools={},
            lookup_retry=True,
            efficient=True,
            check_served_model=lambda *args: None,
        )
    assert result is lookup
    assert options == [("completion", True), ("lookup", True)]
