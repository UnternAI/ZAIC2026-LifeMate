from dataclasses import dataclass
from datetime import datetime
from datetime import timezone
from decimal import Decimal
from types import MappingProxyType

from modules.datagen.contracts.core import ArtifactRef
from modules.datagen.contracts.core import canonical_bytes
from modules.datagen.contracts.core import canonical_hash
from modules.datagen.contracts.registry import PreparedRequest
from modules.datagen.runtime.profiles import CapabilityVerifierID
from modules.datagen.runtime.profiles import TariffVerifierID
from modules.datagen.runtime.profiles import EvidenceVerificationError
from modules.datagen.runtime.profiles import RoleModelProfile
from modules.datagen.runtime.profiles import Provider


@dataclass(frozen=True)
class ReviewedEvidence:
    profile_hash: str
    evidence_hash: str
    sources: tuple[ReviewedSource, ...]


def _deny(reason):
    raise EvidenceVerificationError(reason)


def _utc(value):
    return (
        isinstance(value, datetime)
        and value.tzinfo is not None
        and value.utcoffset() == timezone.utc.utcoffset(value)
    )


class _ReviewedPolicy:
    required_urls = frozenset()

    def __init__(self, *, reviews=None):

        self._reviews = MappingProxyType(dict(reviews or {}))


class FlashV41TariffPolicy(_ReviewedPolicy):


    verifier_id = TariffVerifierID.DEEPSEEK_FLASH_V41
    required_urls = FlashPeakTariffPolicy.required_urls


class GatewayOperatorTariffPolicy(_ReviewedPolicy):


    verifier_id = TariffVerifierID.GATEWAY_OPERATOR
    required_urls = GATEWAY_SOURCE_URLS


class LocalOperatorTariffPolicy(_ReviewedPolicy):
    verifier_id = TariffVerifierID.LOCAL_OPERATOR


class RegistryTokenBoundPolicy:


    def __init__(self, capability_policies, *, pinned_tokenizers=None):
        self._policies = MappingProxyType(dict(capability_policies))
        self._tokenizers = MappingProxyType(dict(pinned_tokenizers or {}))
