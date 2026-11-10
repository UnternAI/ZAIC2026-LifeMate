from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from types import MappingProxyType

from .models import ArtifactRef, canonical_bytes
from .registry_models import PreparedRequest
from .profiles import (CapabilityVerifierID, TariffVerifierID, EvidenceVerificationError,
    RoleModelProfile, Provider)


@dataclass(frozen=True)
class ReviewedEvidence:
    profile_hash: str
    evidence_hash: str
    sources: tuple[ReviewedSource, ...]


def _deny(reason):
    raise EvidenceVerificationError(reason)


def _utc(value):
    return isinstance(value,datetime) and value.tzinfo is not None and value.utcoffset()==timezone.utc.utcoffset(value)


class _ReviewedPolicy:
    required_urls = frozenset()

    def __init__(self, *, reviews=None):

        self._reviews = MappingProxyType(dict(reviews or {}))


class LocalOperatorTariffPolicy(_ReviewedPolicy):
    verifier_id = TariffVerifierID.LOCAL_OPERATOR


class RegistryTokenBoundPolicy:

    def __init__(self, capability_policies, *, pinned_tokenizers=None):
        self._policies = MappingProxyType(dict(capability_policies))
        self._tokenizers = MappingProxyType(dict(pinned_tokenizers or {}))
