from __future__ import annotations


class Agent:
    def setup(self, split: str) -> None:
        pass

    def run(self, sample: dict, env) -> None:
        """Handle one sample by calling env.call(...). The env is created by the pipeline and must not be recreated."""
        raise NotImplementedError


class NoopAgent(Agent):
    """Calls nothing: the out-of-scope baseline."""

    def run(self, sample, env):
        pass
