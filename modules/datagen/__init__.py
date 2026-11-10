from importlib import import_module

__all__ = ["AgentPort", "DispatchPort", "OpenAIAdapter", "AgentResult", "PersistenceRecord",
           "parse_record", "render_example", "render_field_spec"]

_EXPORTS = {
    "AgentPort": (".agents", "AgentPort"),
    "DispatchPort": (".agents", "DispatchPort"),
    "OpenAIAdapter": (".agents", "OpenAIAdapter"),
    "AgentResult": (".models", "AgentResult"),
    "PersistenceRecord": (".models", "PersistenceRecord"),
    "parse_record": (".models", "parse_record"),
    "render_example": (".models", "render_example"),
    "render_field_spec": (".models", "render_field_spec"),
}


def __getattr__(name):
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr = target
    module = import_module(module_name, __name__)
    value = getattr(module, attr)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
