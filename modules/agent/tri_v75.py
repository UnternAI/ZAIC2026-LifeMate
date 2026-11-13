import sys
import warnings
from . import provider as _provider

warnings.warn("modules.agent.tri_v75 is deprecated; use modules.agent.provider:ProviderAgent",
              DeprecationWarning, stacklevel=2)
sys.modules[__name__] = _provider
