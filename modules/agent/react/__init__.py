"""Version-agnostic ReAct engine. See README.md. The v7.5 contract and entrypoints live in modules.agent.v75."""
from .agent import ReactAgent
from .catalog import Catalog, installed_tools
from .config import ReactConfig
from .decoding import BudgetForcing, MarkerResolver
from .executor import ToolExecutor
from .loop import ReactLoop
from .speech import SpeechText, SuppliedThenProvider, public_input, supplied_speech, user_audio_paths
from .types import ASK_TOOL, Contract, Episode, LLM, Step, StopReason, ToolCall, ToolEnv

__all__ = [
    "ASK_TOOL", "BudgetForcing", "Catalog", "Contract", "Episode", "LLM", "MarkerResolver", "ReactAgent", "ReactConfig",
    "ReactLoop", "SpeechText", "Step", "StopReason", "SuppliedThenProvider", "ToolCall", "ToolEnv", "ToolExecutor",
    "installed_tools", "public_input", "supplied_speech", "user_audio_paths",
]
