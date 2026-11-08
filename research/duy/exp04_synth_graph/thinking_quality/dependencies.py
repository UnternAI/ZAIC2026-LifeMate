from __future__ import annotations

_ID = tuple[str, str | int]


def _id(value: object) -> _ID | None:
    if isinstance(value, str) and value:
        return ("str", value)
    if type(value) is int:
        return ("int", value)
    return None


def _ids(value: object) -> set[_ID]:

    found: set[_ID] = set()
    pending = [(value, False)]
    visited: set[tuple[int, bool]] = set()
    while pending:
        current, id_field = pending.pop()
        if isinstance(current, (dict, list)):
            marker = (id(current), id_field)
            if marker in visited:
                continue
            visited.add(marker)
        if isinstance(current, dict):
            for key, child in current.items():
                is_id = isinstance(key, str) and (key == "id" or key.endswith(("_id", "_ids")))
                pending.append((child, is_id))
        elif isinstance(current, list):
            pending.extend((child, id_field) for child in current)
        elif id_field:
            token = _id(current)
            if token is not None:
                found.add(token)
    return found


def dependency_report(
    turns: list[dict], min_chain_nodes: int = 3,
    initial_known_ids: set[str | int] | None = None,
) -> dict:

    if type(min_chain_nodes) is not int or min_chain_nodes < 2:
        raise ValueError("min_chain_nodes must be an integer >= 2")
    reasons: list[str] = []
    edges: list[dict] = []
    decision_turns: list[str | int] = []
    known = {token for value in (initial_known_ids or set()) if (token := _id(value)) is not None}
    origins: dict[_ID, int] = {}
    seen_turn_ids: set[_ID] = set()
    turn_ids: dict[int, str | int] = {}
    path_lengths: dict[int, int] = {}
    if not isinstance(turns, list):
        reasons.append("turns_invalid")
        turns = []

    for index, turn in enumerate(turns):
        prefix = f"turns[{index}]"
        if not isinstance(turn, dict):
            reasons.append(f"{prefix}:turn_invalid")
            continue
        turn_token = _id(turn.get("turn_id"))
        if turn_token is None:
            reasons.append(f"{prefix}:turn_id_invalid")
            continue
        if turn_token in seen_turn_ids:
            reasons.append(f"{prefix}:turn_id_duplicate")
            continue
        seen_turn_ids.add(turn_token)
        calls = turn.get("tool_calls")
        results = turn.get("tool_results")
        valid_calls = isinstance(calls, list) and all(
            isinstance(call, dict) and isinstance(call.get("name"), str)
            and call["name"] and isinstance(call.get("arguments"), dict)
            for call in calls
        )
        valid_results = isinstance(results, list) and all(isinstance(result, dict) for result in results)
        if not valid_calls:
            reasons.append(f"{prefix}:tool_calls_invalid")
        if not valid_results:
            reasons.append(f"{prefix}:tool_results_invalid")
        if not valid_calls or not valid_results:
            continue
        if not calls:
            if results:
                reasons.append(f"{prefix}:results_without_calls")
            continue
        turn_id = turn["turn_id"]
        if len(calls) != 1:


            reasons.append(f"{prefix}:parallel_calls_require_call_level_graph")
        decision_turns.append(turn_id)
        turn_ids[index] = turn_id
        arguments = set().union(*(_ids(call["arguments"]) for call in calls))
        by_source: dict[int, set[_ID]] = {}
        for token in arguments:
            if token in origins:
                by_source.setdefault(origins[token], set()).add(token)
            else:
                known.add(token)
        path_lengths[index] = 1 + max((path_lengths[source] for source in by_source), default=0)
        for source in sorted(by_source):
            edges.append({
                "source_turn_id": turn_ids[source], "target_turn_id": turn_id,
                "ids": [token[1] for token in sorted(by_source[source])],
            })
        for token in _ids(results):
            if token not in known:
                origins.setdefault(token, index)

    max_chain_nodes = max(path_lengths.values(), default=0)
    if max_chain_nodes < min_chain_nodes:
        reasons.append(f"insufficient_dependency_chain:{max_chain_nodes}<{min_chain_nodes}")
    return {
        "passed": not reasons, "max_chain_nodes": max_chain_nodes,
        "edges": edges, "decision_turns": decision_turns, "reasons": reasons,
    }
