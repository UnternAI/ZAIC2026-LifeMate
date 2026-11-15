import argparse
import asyncio
import json
from pathlib import Path
import sys

from modules.datagen.contracts.native import canonical_hash, canonical_bytes
from modules.datagen.contracts.episodes.work import RoundCapture
from modules.datagen.runtime.episode.backends import TeacherBackend
from modules.datagen.runtime.storage.episode_store.blobs import BlobStore
from modules.datagen.sources.base import load_case, train_samples


def prose(case):


    parts = []
    for app in case.public.catalog["apps"]:
        parts.append(app.get("description", ""))
        for tool in app["tools"]:
            parts.append(tool.get("description", ""))
            parts.extend(p.get("description", "") for p in tool["parameters"].get("properties", {}).values())
    return "\n".join(parts)


def scalars(value):
    if isinstance(value, dict):
        return [x for v in value.values() for x in scalars(v)]
    if isinstance(value, (list, tuple)):
        return [x for v in value for x in scalars(v)]
    return [] if value is None else [str(value)]


class CapturedBeforeSend(Exception):
    def __init__(self, request):
        self.request = request


if __name__ == "__main__":
    main()
