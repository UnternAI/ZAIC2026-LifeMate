from copy import deepcopy
from dataclasses import dataclass
import random
from modules.datagen.contracts.core import Contract
from modules.datagen.contracts.core import CaseVersion
from modules.datagen.contracts.core import ToolCall
from modules.datagen.contracts.core import canonical_hash


class NameAliases(Contract):
    apps: dict[str, str]
    tools: dict[str, str]
    arguments: dict[str, dict[str, str]]
    ask_target_parameter: str = "tool_name"


def _unique(mapping):
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("alias map is not bijective")
    return {value: key for key, value in mapping.items()}


def rename_catalog(catalog, aliases):
    _unique(aliases.apps)
    _unique(aliases.tools)
    for mapping in aliases.arguments.values():
        _unique(mapping)
    output = deepcopy(list(catalog))
    names = []
    for app in output:
        source_app = app["id"]
        app["id"] = aliases.apps.get(source_app, source_app)
        for tool in app["tools"]:
            real = tool["name"]
            shown = aliases.tools.get(real, real)
            if real.startswith("sys.") and shown != real:
                raise ValueError("system tool names cannot change")
            if shown.split(".", 1)[0] != app["id"]:
                raise ValueError("shown tool must belong to shown app")
            names.append(shown)
            tool["name"] = shown
            if "app" in tool:
                tool["app"] = app["id"]
            mapping = aliases.arguments.get(real, {})
            params = tool["parameters"]
            props = params["properties"]
            if set(mapping) - set(props):
                raise ValueError("unknown source argument alias")
            actual = {name: mapping.get(name, name) for name in props}
            _unique(actual)
            params["properties"] = {
                actual[name]: value for name, value in props.items()
            }
            if "required" in params:
                params["required"] = [actual[name] for name in params["required"]]
            if "x-one-of" in params:
                params["x-one-of"] = [
                    [actual[name] for name in group] for group in params["x-one-of"]
                ]

            def refs(schema):
                if isinstance(schema, dict):
                    value = schema.get("x-ref")
                    if isinstance(value, str) and "." in value:
                        app_id, tail = value.split(".", 1)
                        schema["x-ref"] = aliases.apps.get(app_id, app_id) + "." + tail
                    for child in schema.values():
                        refs(child)
                elif isinstance(schema, list):
                    for child in schema:
                        refs(child)

            refs(params)
    if len(set(names)) != len(names) or len({a["id"] for a in output}) != len(output):
        raise ValueError("catalog aliases collide with unchanged identifiers")
    return tuple(output)


def rename_call(call, aliases, *, reverse=False):
    tools = _unique(aliases.tools) if reverse else aliases.tools
    name = call["name"]
    real = tools.get(name, name) if reverse else name
    mapping = aliases.arguments.get(real, {})
    if reverse:
        mapping = _unique(mapping)
    arguments = {
        mapping.get(key, key): deepcopy(value)
        for key, value in call["arguments"].items()
    }
    if len(arguments) != len(call["arguments"]):
        raise ValueError("argument alias collision")
    if name == "sys.ask_missing_info":
        target_key = aliases.ask_target_parameter
        target = arguments.get(target_key)
        if isinstance(target, str):
            source_target = tools.get(target, target) if reverse else target
            params = aliases.arguments.get(source_target, {})
            if reverse:
                params = _unique(params)
            arguments[target_key] = tools.get(target, target)
            if isinstance(arguments.get("params"), list):
                arguments["params"] = [
                    params.get(key, key) for key in arguments["params"]
                ]
    return {"name": tools.get(name, name), "arguments": arguments}


def generate_aliases(catalog, *, seed):
    rng = random.Random(seed)

    def name(prefix):
        return prefix + "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=12))

    apps = {}
    tools = {}
    args = {}
    for app in catalog:
        if app["id"] == "sys":
            continue
        apps[app["id"]] = name("app_")
        for tool in app["tools"]:
            tools[tool["name"]] = apps[app["id"]] + "." + name("tool_")
            args[tool["name"]] = {
                key: name("arg_") for key in tool["parameters"]["properties"]
            }
    aliases = NameAliases(apps=apps, tools=tools, arguments=args)
    rename_catalog(catalog, aliases)
    return aliases


class AliasedSession:
    def __init__(self, inner, source, aliases):
        self.inner = inner
        self.aliases = aliases
        self.shown_catalog = rename_catalog(source.catalog, aliases)
        self.expected_calls = []
        if inner.get_tool_calls():
            raise ValueError("renamed environment must start unused")

    def validate(self, name, arguments=None):
        from modules.datagen.contracts.schema_dialect import schema_validate

        call = {"name": name, "arguments": arguments or {}}
        errors = schema_validate(call, {"apps": list(self.shown_catalog)})
        if errors and not errors[0].get("ok"):
            return errors[0]
        real = rename_call(call, self.aliases, reverse=True)
        return self.inner.validate(real["name"], real["arguments"])

    def call(self, name, arguments=None):
        if not self.validate(name, arguments).get("ok"):
            raise ValueError("invalid shown call must not execute")
        self.get_tool_calls()
        real = rename_call(
            {"name": name, "arguments": arguments or {}}, self.aliases, reverse=True
        )
        result = self.inner.call(real["name"], real["arguments"])
        self.expected_calls.append(real)
        self.get_tool_calls()
        return result

    def get_tool_calls(self):
        actual = self.inner.get_tool_calls()
        if canonical_hash(actual) != canonical_hash(self.expected_calls):
            raise ValueError(
                "underlying environment contains unrecorded or changed calls"
            )
        return [rename_call(call, self.aliases) for call in actual]

    def get_state(self):
        return self.inner.get_state()

    def get_state_hash(self):
        return self.inner.get_state_hash()


@dataclass(frozen=True)
class RenameBinding:
    source: CaseVersion
    aliases: NameAliases
    shown: CaseVersion | None = None


class RenamedExecutionFactory:

    def owns(self, case):
        return case.case_hash in self._bindings

    def __call__(self, case, environment_id, *, purpose):
        if not self.owns(case):
            raise ValueError("renamed case lacks its frozen source binding")
        binding, digest = self._bindings[case.case_hash]
        shown = binding.shown or rename_case(binding.source, binding.aliases)
        if (
            canonical_hash(binding.aliases) != digest
            or shown.case_hash != case.case_hash
        ):
            raise ValueError("renamed source binding changed")
        inner = self.train(binding.source, environment_id, purpose=purpose)
        return AliasedSession(inner, binding.source, binding.aliases)
