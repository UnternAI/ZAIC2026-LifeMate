import json
from pathlib import Path
from unittest.mock import patch

import pytest

from modules.datagen.cli import main
from modules.datagen.contracts.jobs import JobPolicy
from modules.datagen.evaluation.teacher_history import inspect_teacher_history
from modules.datagen.pipelines.supplied.config import JobRecipe
from modules.datagen.runtime.storage.archive import RunArchive
from modules.datagen.contracts.core import canonical_bytes
from tests.datagen.test_job_cli_e2e import invented_fixture
from tests.datagen.test_job_protocol import native_response


def test_enrichment_resume_never_repeats_physical_draw(tmp_path):
    owner, sent, args = enrichment(tmp_path)
    assert main(["prepare", *args], job_owner_suite=owner) == 0
    assert main(["run", "--execute", *args], job_owner_suite=owner) == 0
    before = len(sent)
    assert main(["run", "--execute", *args], job_owner_suite=owner) == 0
    assert len(sent) == before == 2


def test_enrichment_rejected_candidate_consumes_bounded_attempts(tmp_path):
    owner, sent, args = enrichment(
        tmp_path, attempts=3, mandatory=1, candidate_status="fail"
    )
    assert main(["prepare", *args], job_owner_suite=owner) == 0
    assert main(["run", "--execute", *args], job_owner_suite=owner) == 0
    assert len(sent) == 3
    archive = RunArchive(tmp_path / "run")
    assert not any(
        r.record_type == "candidate_disposition" and r.disposition == "accepted"
        for r in archive.records
    )
    assert len([r for r in archive.records if r.record_type == "job_candidate"]) == 3


def test_enrichment_malformed_capture_blocks_instead_of_blind_retry(tmp_path):
    owner, sent, args = enrichment(tmp_path, attempts=3, mandatory=1)

    def invalid(profile):
        result = native_response(profile)
        result["choices"][0]["message"]["tool_calls"][0]["function"].pop("name")
        return result

    with patch.dict(invented_fixture.__globals__, native_response=invalid):
        assert main(["prepare", *args], job_owner_suite=owner) == 0
        assert main(["run", "--execute", *args], job_owner_suite=owner) == 0
    assert len(sent) == 1
    archive = RunArchive(tmp_path / "run")
    assert any(
        r.record_type == "candidate_disposition" and r.disposition == "blocked_infra"
        for r in archive.records
    )


def test_enrichment_request_ceiling_is_global(tmp_path):
    owner, sent, args = enrichment(tmp_path, requests=1)
    assert main(["prepare", *args], job_owner_suite=owner) == 0
    main(["run", "--execute", *args], job_owner_suite=owner)
    assert len(sent) <= 1
