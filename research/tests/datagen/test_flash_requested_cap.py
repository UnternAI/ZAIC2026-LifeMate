from datetime import timezone
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from modules.datagen.checks.policies import (
    FlashCapabilityPolicy,
    FlashRequestedCapCapabilityPolicy,
    FlashV41TariffPolicy,
    RegistryTokenBoundPolicy,
    ReviewedEvidence,
    ReviewedSource,
    maintained_policy_configuration,
)
from modules.datagen.contracts.core import canonical_bytes
from modules.datagen.contracts.core import canonical_hash
from modules.datagen.contracts.registry import (
    PreparedRequest,
    RegistryInputTokenBound,
    RequestProvenance,
)
from modules.datagen.runtime.profiles import (
    CapabilityVerifierID,
    EvidenceVerificationError,
    RoleModelProfile,
    TariffVerifierID,
)
from tests.datagen.test_profiles import NOW, profile_values, ref, registry


def prepared_bound(profile, *, input_tokens=100, method="pinned_tokenizer"):
    body = ref(
        canonical_bytes(
            {
                "model": profile.requested_model,
                "max_tokens": profile.parameters.max_output_tokens,
            }
        )
    )
    prepared = PreparedRequest(
        schema_version="2",
        role="solver",
        profile_id=profile.profile_id,
        profile_hash=profile.digest(),
        registry_hash="b" * 64,
        request_hash="c" * 64,
        output_schema_hash="d" * 64,
        recipe_hash="e" * 64,
        wire_body_hash=body.sha256,
        wire_body=body,
        method="POST",
        endpoint_url=profile.endpoint_url,
        parameter_policy_hash=profile.parameters.digest(),
        capability_hash=profile.capability.digest(),
        tariff_hash=profile.tariff.digest(),
    )
    bound = RegistryInputTokenBound(
        method=method,
        input_tokens=input_tokens,
        output_tokens=profile.parameters.max_output_tokens,
        prepared_request_hash=prepared.digest(),
        model_hash=profile.model_hash,
        tokenizer_hash=profile.tokenizer_hash,
        evidence_refs=(ref(),),
        **{name: getattr(prepared, name) for name in RequestProvenance.model_fields},
    )
    return prepared, bound


def test_old_independent_bounds_cannot_adopt_lower_tokenizer_counts():
    profile = registry().profiles[0]
    prepared, bound = prepared_bound(profile)
    with pytest.raises(ValueError, match="maxima"):
        bound.validate_for(prepared, profile)
    full = bound.model_copy(
        update={
            "input_tokens": profile.input_capacity,
            "output_tokens": profile.max_output_tokens,
        }
    )
    full.validate_for(prepared, profile)


def test_old_policy_never_routes_a_pinned_deepseek_counter():
    profile = registry().profiles[0]
    prepared, bound = prepared_bound(profile)
    bound = bound.model_copy(
        update={
            "input_tokens": profile.input_capacity,
            "output_tokens": profile.max_output_tokens,
        }
    )
    ledger = SimpleNamespace(
        registry=SimpleNamespace(for_role=lambda role: profile),
        clock=SimpleNamespace(now=lambda: NOW),
    )
    policy = FlashCapabilityPolicy()
    with patch.object(FlashCapabilityPolicy, "verify", return_value=None):
        tokens = RegistryTokenBoundPolicy(
            {policy.verifier_id: policy},
            pinned_tokenizers={profile.profile_id: lambda *args: True},
        )
        assert not tokens(bound, ledger)
