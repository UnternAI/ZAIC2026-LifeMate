from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import random


from .job_models import JobPacket
from .job_teacher_checker import TeacherSelectionReference, grade_teacher_response, selection_checker_hash
from .teacher_run_export import export_run, read_jsonl


def append(path: Path, row: dict) -> None:
    with path.open('a', encoding='utf-8', newline='\n') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')
        f.flush()
        os.fsync(f.fileno())


class TeacherRun:

    def body(self, packet) -> dict:
        return {'model': self.client.model, 'messages': list(packet.messages), 'tools': list(packet.tools),
                'max_tokens': self.a.max_tokens}


    async def run(self, keys) -> str:
        queue = asyncio.Queue()
        for key in keys:
            queue.put_nowait(key)

        async def worker():
            while not self.stopped and not queue.empty():
                await self.step(queue.get_nowait())

        await asyncio.gather(*(worker() for _ in range(self.a.workers)))
        return self.stopped or 'completed'


def check_manifest(out: Path, manifest: dict) -> None:
    path = out / 'manifest.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != manifest:
            raise ValueError('run configuration changed since the first launch; use a new --out')
    else:
        path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    raise SystemExit(main())
