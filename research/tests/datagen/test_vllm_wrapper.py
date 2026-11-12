import json
from pathlib import Path

import pytest

from modules.datagen.contracts.core import canonical_bytes, canonical_hash
from modules.datagen.contracts.registry import CaptureVerificationError
from modules.datagen.runtime.profiles import RoleModelProfile, RoleModelRegistry
from modules.datagen.runtime.provider_verify import decode_native_response
from tests.datagen.test_profiles import profile_values

ROOT = Path(__file__).resolve().parents[2]


def test_known_wrapper_projects_only_metadata_without_rewriting_text_or_arguments():
    profile, body = fixture()
    raw = json.dumps(body, ensure_ascii=False, indent=3).encode()
    before = bytes(raw)
    result = decode_native_response(raw, profile)
    assert result.continuation == body["choices"][0]["text"].encode()
    assert result.termination == "stop"
    assert raw == before
    assert '"z":2,"a":1' in result.continuation.decode()


def test_stop_reason_must_match_exact_configured_stop_and_stop_finish():
    profile, body = fixture()
    values = profile.model_dump(mode="python")
    values["parameters"]["stop"] = ("<|im_end|>",)
    from modules.datagen.runtime.profiles import ParameterPolicy

    values["capability"]["parameter_policy_hash"] = ParameterPolicy.model_validate(
        values["parameters"]
    ).digest()
    profile = RoleModelProfile.model_validate(values)
    body["choices"][0]["stop_reason"] = "<|im_end|>"
    result = decode_native_response(canonical_bytes(body), profile)
    assert result.termination == "stop"
    body["choices"][0]["finish_reason"] = "length"
    with pytest.raises(CaptureVerificationError):
        decode_native_response(canonical_bytes(body), profile)


def test_vllm_allowlist_never_expands_chat_wrappers():
    profile, body = fixture()
    profile = RoleModelProfile.model_validate(profile_values(student=False))
    body["model"] = profile.expected_response_models[0]
    body["object"] = "chat.completion"
    with pytest.raises(CaptureVerificationError):
        decode_native_response(canonical_bytes(body), profile)
