from importlib import import_module as _import_module
import sys as _sys
import warnings as _warnings

from modules.agent.v9 import V9Agent, V9Config, V75Agent, V75Config, V75Contract, get_env

_warnings.warn(
    "modules.agent.v75 is deprecated; use modules.agent.v9 instead",
    DeprecationWarning,
    stacklevel=2,
)


for _name in (
    "agent", "asr_post", "backend", "contract", "data", "decoding", "env",
    "execution", "harness", "llm", "local_eval", "prompt", "speech_placebo",
    "spoken", "support", "temporal_ir", "textnorm", "timeutil", "toolcall",
):
    _module = _import_module(f"modules.agent.v9.{_name}")
    _sys.modules[f"{__name__}.{_name}"] = _module
    globals()[_name] = _module

__all__ = ["V9Agent", "V9Config", "V75Agent", "V75Config", "V75Contract", "get_env"]

del _name, _module
