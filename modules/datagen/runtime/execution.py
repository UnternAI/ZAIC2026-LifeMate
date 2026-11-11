from __future__ import annotations

from copy import deepcopy
import threading
import json
from typing import Callable
from typing import Literal
from typing import Protocol
from uuid import uuid4

from pydantic import JsonValue

from modules.datagen.contracts.core import ArtifactRef
from modules.datagen.contracts.core import AttemptRecord
from modules.datagen.contracts.core import CaseVersion
from modules.datagen.contracts.core import Contract
from modules.datagen.contracts.core import DecisionEvidence
from modules.datagen.contracts.core import DecisionGen
from modules.datagen.contracts.core import Digest
from modules.datagen.contracts.core import RunPlan
from modules.datagen.contracts.core import SolverAttempt
from modules.datagen.contracts.core import ToolCall
from modules.datagen.contracts.core import canonical_bytes
from modules.datagen.contracts.core import canonical_hash
from modules.datagen.runtime.rendering.visibility import project_solver


class RuntimeFailure(ValueError):
    pass


class Environment(Protocol):
    def validate(self, name: str, arguments: dict) -> dict: ...
    def call(self, name: str, arguments: dict) -> dict: ...
    def get_tool_calls(self) -> list[dict]: ...
    def get_state(self) -> dict: ...
    def get_state_hash(self) -> str: ...


class RuntimeEvidencePort(Protocol):
    plan: RunPlan

    def put_artifact(self, payload: bytes) -> ArtifactRef: ...
    def checkpoint_attempt(self, attempt: SolverAttempt) -> ArtifactRef: ...
    def attempt_checkpoints(self, attempt_id: str) -> tuple: ...
    def record_evidence(self, record: AttemptRecord) -> None: ...
    def records(self, record_type: str | None = None) -> tuple: ...


class ResultProjection(Contract):


    result: JsonValue
    truncated: bool = False
    renderer_hash: Digest


class StateSnapshot(Contract):
    state_ref: ArtifactRef
    state_hash: Digest


class StateTransition(Contract):


    purpose: Literal["solver", "reference_evaluation"]
    execution_id: str
    case_hash: Digest
    turn_index: int
    call_id: str
    before: StateSnapshot
    after: StateSnapshot


class Observation(Contract):
    turn_index: int
    call_id: str
    call: ToolCall | None
    executed: bool
    raw_result: dict[str, JsonValue] | None
    raw_result_ref: ArtifactRef | None
    raw_result_text_ref: ArtifactRef | None = None
    projected_result: JsonValue | None
    visible_observation: dict[str, JsonValue] | None
    truncated: bool
    renderer_hash: Digest | None
    validation_errors: tuple[str, ...]
    infrastructure_error: str | None
    receipt_ref: ArtifactRef
    state_transition: StateTransition | None = None

    def receipt_bytes(self) -> bytes:
        return canonical_bytes(self.model_dump(mode="json", exclude={"receipt_ref"}))


class ReferenceReceipt(Contract):
    purpose: Literal["reference_evaluation"] = "reference_evaluation"
    evaluation_id: str
    environment_id: str
    case_hash: Digest
    calls: tuple[ToolCall, ...]
    observations: tuple[Observation, ...]
    final_state: dict[str, JsonValue]
    final_state_hash: Digest
    termination: Literal["completed", "ask", "invalid", "infra_error"]
    evidence_refs: tuple[ArtifactRef, ...]


class SyntheticSessionFactory:


    def __init__(self, session_type: Callable | None = None):
        if session_type is None:
            from common.env import zaic_tools

            session_type = zaic_tools("train").Session
        self.session_type = session_type

    def __call__(
        self, case: CaseVersion, environment_id: str, *, purpose: str
    ) -> Environment:
        if case.source_kind != "invented":
            raise RuntimeFailure(
                "synthetic Session construction requires an invented source"
            )
        installed = case.context.get("installed_apps")
        now = case.context.get("current_time")
        if not isinstance(installed, dict) or not isinstance(now, str):
            raise RuntimeFailure(
                "synthetic Session needs installed_apps and current_time"
            )
        tools = []
        for app, value in installed.items():
            if not isinstance(value, dict) or not isinstance(value.get("tools"), list):
                raise RuntimeFailure("installed app must declare its visible tools")
            for name in value["tools"]:
                if not isinstance(name, str) or not name.startswith(app + "."):
                    raise RuntimeFailure("installed tool does not belong to its app")
                tools.append(name)
        entry = deepcopy(case.initial_world)

        entry["_meta"] = {"current_time": now, "tools": tools}
        catalog = deepcopy(list(case.catalog))
        if catalog and all("tools" in app for app in catalog):
            catalog = {"apps": catalog}
        return self.session_type(environment_id, entry, catalog)


class LiveSession:


    def __init__(
        self, owner: object, case: CaseVersion, env: Environment, attempt: SolverAttempt
    ):
        self._owner = owner
        self._case = case
        self._env = env
        self._attempt = attempt
        self._observations: list[Observation] = []
        self._checkpoint_refs: list[ArtifactRef] = []

    @property
    def attempt(self) -> SolverAttempt:
        return self._attempt.model_copy(deep=True)

    @property
    def observations(self) -> tuple[Observation, ...]:
        return tuple(
            observation.model_copy(deep=True) for observation in self._observations
        )

    @property
    def checkpoint_refs(self) -> tuple[ArtifactRef, ...]:
        return tuple(self._checkpoint_refs)


class Runtime:
    def __init__(
        self,
        env_factory: Callable,
        evidence_port: RuntimeEvidencePort,
        *,
        max_decisions: int = 8,
        observation_projector: Callable[[ToolCall, dict], ResultProjection]
        | None = None,
    ):
        if isinstance(max_decisions, bool) or not 1 <= max_decisions <= 8:
            raise RuntimeFailure("max_decisions must be within 1..8")
        from modules.datagen.contracts.registry import parse_run_plan

        frozen_plan = parse_run_plan(canonical_bytes(evidence_port.plan))
        self.env_factory = env_factory
        self.evidence_port = evidence_port


        self.max_decisions = min(max_decisions, frozen_plan.max_decisions)
        self.observation_projector = observation_projector
        self._lock = threading.RLock()
        self._owner = object()
        self._attempt_ids: set[str] = set()
        self._environments: list[Environment] = []

    def _new_environment(self, case, environment_id, purpose):
        env = self.env_factory(case, environment_id, purpose=purpose)
        if any(env is prior for prior in self._environments) or env.get_tool_calls():
            raise RuntimeFailure(
                "each attempt/evaluation requires a fresh unused environment"
            )
        self._environments.append(env)
        return env

    def _checkpoint(self, session: LiveSession, attempt: SolverAttempt) -> None:

        ref = self.evidence_port.checkpoint_attempt(attempt)
        session._attempt = attempt
        session._checkpoint_refs.append(ref)

    def start_attempt(self, case: CaseVersion, attempt_id: str) -> LiveSession:
        with self._lock:
            case = CaseVersion.model_validate(case.model_dump(mode="python"))
            if (
                not attempt_id
                or attempt_id in self._attempt_ids
                or self.evidence_port.attempt_checkpoints(attempt_id)
                or any(
                    record.attempt.attempt_id == attempt_id
                    for record in self.evidence_port.records("attempt")
                )
            ):
                raise RuntimeFailure(
                    "attempt identity has already been used or is invalid"
                )
            self._attempt_ids.add(
                attempt_id
            )
            environment_id = "solver-" + uuid4().hex
            env = self._new_environment(case, environment_id, "solver")
            attempt = SolverAttempt(
                attempt_id=attempt_id,
                slot_id=case.slot_id,
                case_hash=case.case_hash,
                recipe_hash=case.recipe_hash,
                environment_id=environment_id,
                initial_packet=project_solver(case),
                decisions=(),
                final_state=None,
                final_state_hash=None,
                termination="running",
                evidence_refs=(),
            )
            session = LiveSession(self._owner, case, env, attempt)
            try:
                self._checkpoint(session, attempt)
            except Exception as exc:
                session._attempt = attempt.model_copy(
                    update={"termination": "infra_error"}
                )
                raise RuntimeFailure("initial attempt checkpoint failed") from exc
            return session

    @staticmethod
    def _catalog_names(case: CaseVersion) -> set[str]:
        names = set()
        for item in case.catalog:
            if isinstance(item.get("name"), str):
                names.add(item["name"])
            for tool in item.get("tools", []):
                if isinstance(tool, dict) and isinstance(tool.get("name"), str):
                    names.add(tool["name"])
        return names

    def _validate(self, case, env, decision) -> tuple[str, ...]:
        call = decision.call
        if call is None:
            return ()
        errors = []
        if (decision.kind == "ask") != (call.name == "sys.ask_missing_info"):
            errors.append("ask kind must match the system ask tool")
        if call.name not in self._catalog_names(case):
            errors.append("tool is absent from the visible catalog")
        validation = env.validate(call.name, deepcopy(call.arguments))
        if validation.get("ok") is not True:
            errors.append(
                str(validation.get("error") or "environment schema validation failed")
            )
        return tuple(errors)

    def _snapshot(self, env) -> StateSnapshot:
        state = env.get_state()
        state_hash = env.get_state_hash()
        state_ref = self.evidence_port.put_artifact(canonical_bytes(state))
        return StateSnapshot(state_ref=state_ref, state_hash=state_hash)


    def _finish(self, session, attempt):
        state = session._env.get_state()
        state_hash = session._env.get_state_hash()
        state_ref = self.evidence_port.put_artifact(canonical_bytes(state))
        attempt = attempt.model_copy(
            update={
                "final_state": deepcopy(state),
                "final_state_hash": state_hash,
                "evidence_refs": attempt.evidence_refs + (state_ref,),
            }
        )
        self._checkpoint(session, attempt)
        self.evidence_port.record_evidence(AttemptRecord(attempt=attempt))

    def step(self, session: LiveSession, decision: DecisionGen) -> Observation:
        with self._lock:
            if (
                session._owner is not self._owner
                or session._attempt.termination != "running"
            ):
                raise RuntimeFailure("session is foreign, terminal or blocked")
            decision = DecisionGen.model_validate(decision.model_dump(mode="python"))
            attempt = session._attempt
            index = len(attempt.decisions)
            if index >= self.max_decisions:
                raise RuntimeFailure("decision limit reached")
            try:
                errors = self._validate(session._case, session._env, decision)
                decision_ref = self.evidence_port.put_artifact(
                    canonical_bytes(decision)
                )
                pending = DecisionEvidence(
                    turn_index=index,
                    decision=decision,
                    call_id=uuid4().hex,
                    visible_packet_hash=canonical_hash(
                        project_solver(session._case, attempt).request_bytes()
                    ),
                    decision_ref=decision_ref,
                    observation=None,
                    observation_ref=None,
                    validation_errors=errors,
                )
                attempt = attempt.model_copy(
                    update={
                        "decisions": attempt.decisions + (pending,),
                        "evidence_refs": attempt.evidence_refs + (decision_ref,),
                    }
                )
                self._checkpoint(session, attempt)
                observation = self._observe(
                    session._env,
                    decision,
                    index,
                    pending.call_id,
                    errors,
                    case_hash=session._case.case_hash,
                    execution_id=attempt.attempt_id,
                    purpose="solver",
                )
                session._observations.append(observation)
                completed = pending.model_copy(
                    update={
                        "observation": observation.visible_observation,
                        "observation_ref": observation.receipt_ref
                        if observation.visible_observation is not None
                        else None,
                    }
                )
                refs = (observation.receipt_ref,) + (
                    (observation.raw_result_ref,) if observation.raw_result_ref else ()
                )
                termination = "running"
                if observation.infrastructure_error:
                    termination = "infra_error"
                elif decision.kind in {"stop", "empty"} or (
                    decision.kind == "ask" and observation.executed
                ):
                    termination = decision.kind
                elif index + 1 == self.max_decisions:
                    termination = "limit"
                attempt = attempt.model_copy(
                    update={
                        "decisions": attempt.decisions[:-1] + (completed,),
                        "evidence_refs": attempt.evidence_refs + refs,
                        "termination": termination,
                    }
                )
                if termination == "running":
                    self._checkpoint(session, attempt)
                else:
                    self._finish(session, attempt)
                return observation.model_copy(deep=True)
            except Exception as exc:
                session._attempt = session._attempt.model_copy(
                    update={"termination": "infra_error"}
                )
                raise RuntimeFailure(
                    "runtime evidence or environment transition failed; do not replay"
                ) from exc

    def evaluate_reference(self, case: CaseVersion) -> ReferenceReceipt:

        with self._lock:
            case = CaseVersion.model_validate(case.model_dump(mode="python"))
            evaluation_id, environment_id = uuid4().hex, "reference-" + uuid4().hex
            env = self._new_environment(case, environment_id, "reference_evaluation")
            observations, refs = [], []
            terminal = "completed"
            asked = False
            for index, call in enumerate(case.reference_calls):
                decision = DecisionGen(
                    kind="ask" if call.name == "sys.ask_missing_info" else "act",
                    reasoning="",
                    call=call,
                )
                errors = self._validate(case, env, decision)
                if asked:
                    errors += ("reference contains a call after ask",)
                refs.append(
                    self.evidence_port.put_artifact(
                        canonical_bytes(
                            {
                                "purpose": "reference_evaluation",
                                "evaluation_id": evaluation_id,
                                "case_hash": case.case_hash,
                                "turn_index": index,
                                "decision": decision.model_dump(mode="json"),
                            }
                        )
                    )
                )
                observation = self._observe(
                    env,
                    decision,
                    index,
                    uuid4().hex,
                    errors,
                    project=False,
                    case_hash=case.case_hash,
                    execution_id=evaluation_id,
                    purpose="reference_evaluation",
                )
                observations.append(observation)
                refs.extend(
                    [observation.receipt_ref]
                    + (
                        [observation.raw_result_ref]
                        if observation.raw_result_ref
                        else []
                    )
                )
                if observation.infrastructure_error:
                    terminal = "infra_error"
                    break
                if errors:
                    terminal = "invalid"
                elif decision.kind == "ask":
                    asked = True
                    terminal = "ask"
            state = env.get_state()
            refs.append(self.evidence_port.put_artifact(canonical_bytes(state)))
            return ReferenceReceipt(
                evaluation_id=evaluation_id,
                environment_id=environment_id,
                case_hash=case.case_hash,
                calls=tuple(item.call for item in observations),
                observations=tuple(observations),
                final_state=state,
                final_state_hash=env.get_state_hash(),
                termination=terminal,
                evidence_refs=tuple(refs),
            )
