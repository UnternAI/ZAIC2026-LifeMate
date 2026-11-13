from importlib import import_module

__all__ = ["ASRPipeline", "GipConfig", "GipDecoder", "WhisperDecoder", "transcriber_for_split", "EnsembleASRProvider"]

_EXPORTS = {"ASRPipeline": ".pipeline", "transcriber_for_split": ".pipeline",
            "GipConfig": ".gip", "GipDecoder": ".gip", "WhisperDecoder": ".whisper", "EnsembleASRProvider": ".provider"}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
