from __future__ import annotations
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Mapping, Callable, TYPE_CHECKING
from types import MappingProxyType

from .models import CaseVersion, Digest, canonical_bytes, canonical_hash
from .profiles import RoleModelRegistry, RuntimeFactoryID
from .config import RecipeConfig
from .registry_models import RegistryRecipeIdentity, RegistryRunPlan

if TYPE_CHECKING:
    from .ledger import Ledger
    from .render import RendererPin


def maintained_stack_fingerprint():
    root=Path(__file__).parent
    return canonical_hash({name:canonical_hash((root/name).read_bytes()) for name in STACK_MODULES})


@dataclass(frozen=True)
class ProfiledRuntimeInputs:
    registry: RoleModelRegistry
    identity: RegistryRecipeIdentity
    cases: Mapping
    criteria_registry: object
    renderer_pin: object
    env_factory: Callable | None
    clients: Mapping | None
    input_bound_factory: Callable
    mode_config: object
    capability_policies: Mapping
    tariff_policies: Mapping
    token_bound_policy: Callable
    clock: object
    proof_ports: Mapping | None = None
    proof_ports_factory: Callable | None = None
    prerequisite_artifacts: Mapping[str,bytes] = field(default_factory=dict)
    preparation_seal: Digest | None = None
    case_preparer: Callable[[Ledger, RendererPin, Mapping[str,CaseVersion]], Mapping[str,CaseVersion]] | None = None
    env_factory_factory: Callable[[Ledger], Callable] | None = None
    world_preflight: Callable[[CaseVersion],tuple[str,...]] | None = None
    prepared_env_factory: Callable[[Ledger, RendererPin, Mapping[str,CaseVersion]], Callable] | None = None
    budget_carry: object | None = None
    budget_carry_verifier: Callable | None = None


def close_renderer_resources(pin):

    closer=getattr(pin,'close_resources',None)
    if closer is not None:closer()


@dataclass(frozen=True)
class RuntimeComposition:
    workflow: object
    plan: RegistryRunPlan
    cases: Mapping
    renderer_pin: object
    clients: Mapping

    async def close(self):
        try:
            for client in self.clients.values():await client.close()
        finally:
            try:self.workflow.ledger.close()
            finally:close_renderer_resources(self.renderer_pin)


def compose_profiled(recipe, out: Path, *, inputs: ProfiledRuntimeInputs) -> RuntimeComposition:
    try:return _compose_profiled(recipe,out,inputs=inputs)
    except BaseException:
        close_renderer_resources(inputs.renderer_pin)
        raise


REVIEWED_RUNTIME_INPUTS: Mapping[str, ProfiledRuntimeInputs] = MappingProxyType({})


@dataclass(frozen=True)
class ProfiledRuntimeFactory:
    inputs: ProfiledRuntimeInputs | None = None

    def __call__(self, recipe, out):
        from .config import capabilities, require_finite_ceilings
        require_finite_ceilings(recipe)
        inputs=self.inputs if self.inputs is not None else REVIEWED_RUNTIME_INPUTS.get(recipe.digest)
        if inputs is None:
            raise ValueError('execution blocked: '+', '.join(capabilities(recipe)['blockers']))
        return compose_profiled(recipe,out,inputs=inputs)


def registered_factory(factory_id):
    if factory_id!=RuntimeFactoryID.PROFILED:raise ValueError('unsupported runtime factory')
    return ProfiledRuntimeFactory()
