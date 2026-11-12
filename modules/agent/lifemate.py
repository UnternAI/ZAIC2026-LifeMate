from modules.agent.v75 import V75Agent, V75Config


class LifeMateAgent(V75Agent):
    """Packaged LifeMate agent: V75Agent with no behaviour changes."""


LifeMateConfig = V75Config

__all__ = ["LifeMateAgent", "LifeMateConfig"]
