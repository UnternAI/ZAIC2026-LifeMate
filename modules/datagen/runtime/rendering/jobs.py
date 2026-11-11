from copy import deepcopy
from typing import Literal
from modules.datagen.contracts.core import Contract
from modules.datagen.contracts.core import Nonempty
from modules.datagen.contracts.core import canonical_hash


class FunctionAlias(Contract):
    source: Nonempty
    wire: Nonempty


class NativeNameProjection(Contract):
    schema_version: Literal["3"] = "3"
    projection_id: Literal["structured_function_identifier.v1"] = (
        "structured_function_identifier.v1"
    )
    aliases: tuple[FunctionAlias, ...]

    def model_post_init(self, context):
        sources = [a.source for a in self.aliases]
        wire = [a.wire for a in self.aliases]
        if len(set(sources)) != len(sources) or len(set(wire)) != len(wire):
            raise ValueError("ambiguous or duplicate structured tool name")

    @classmethod
    def from_tools(cls, tools):
        aliases = []
        for tool in tools:
            if tool.get("type") != "function" or not isinstance(
                tool.get("function"), dict
            ):
                raise ValueError("only native function tool schemas can be projected")
            name = tool["function"].get("name")
            if not isinstance(name, str) or not name:
                raise ValueError("function schema name required")
            aliases.append(FunctionAlias(source=name, wire=name.replace(".", "_")))
        return cls(aliases=tuple(aliases))

    def source_name(self, name):
        mapping = {a.wire: a.source for a in self.aliases}
        if name in mapping:
            return mapping[name]
        if name in {a.source for a in self.aliases}:
            return name
        raise ValueError("response function is absent from supplied tool schema")

    def wire_name(self, name):
        mapping = {a.source: a.wire for a in self.aliases}
        if name in mapping:
            return mapping[name]
        if name in {a.wire for a in self.aliases}:
            return name
        raise ValueError("history function is absent from supplied tool schema")

    def apply(self, body):
        projected = deepcopy(body)
        for tool in projected.get("tools", ()):
            tool["function"]["name"] = self.wire_name(tool["function"]["name"])
        for message in projected.get("messages", ()):
            if message.get("role") == "assistant":
                for call in message.get("tool_calls", ()):
                    if call.get("type") != "function":
                        raise ValueError("unsupported history tool-call type")
                    call["function"]["name"] = self.wire_name(call["function"]["name"])
        return projected


def project_wire_identifiers(body):
    if not body.get("tools"):
        return deepcopy(body)
    return NativeNameProjection.from_tools(body["tools"]).apply(body)


PROJECTION_HASH = canonical_hash(
    {
        "version": "structured_function_identifier.v1",
        "paths": (
            "tools[].function.name",
            "messages[role=assistant].tool_calls[].function.name",
        ),
        "alias": "dot_to_underscore",
        "collisions": "reject",
        "literal_strings": "opaque",
    }
)


def inject_selected_reasoning(packet, selected):

    from modules.datagen.checks.engine import strict_json

    projection = NativeNameProjection.from_tools(packet.tools)

    def actions(message):
        return tuple(
            (
                projection.source_name(call["function"]["name"]),
                canonical_hash(strict_json(call["function"]["arguments"])),
            )
            for call in message.get("tool_calls", ())
        )

    def inject(messages):
        values = deepcopy(list(messages))
        for source in selected:
            expected = actions(source)
            matches = [
                message
                for message in values
                if message.get("role") == "assistant"
                and message.get("tool_calls")
                and actions(message) == expected
            ]
            if len(matches) != 1:
                raise ValueError(
                    "selected action must uniquely match supplied assistant prefix"
                )
            matches[0]["reasoning_content"] = source.get("reasoning_content")
        return tuple(values)

    return packet.model_copy(
        update={
            "messages": inject(packet.messages),
            "history": inject(packet.history) if packet.history else (),
        }
    )
