import sys
import warnings

from modules.asr import provider as _provider

warnings.warn("hau_asr.bridge is deprecated; use modules.asr.provider:EnsembleASRProvider",
              DeprecationWarning, stacklevel=2)
sys.modules[__name__] = _provider
