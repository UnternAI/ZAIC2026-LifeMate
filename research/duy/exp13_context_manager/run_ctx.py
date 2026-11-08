import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
tri_run = importlib.util.module_from_spec(spec); spec.loader.exec_module(tri_run)


def main():
    src = Path(sys.argv[sys.argv.index("--tri-src") + 1]).resolve()
    sys.path.insert(0, str(src))
    from lifemate import agent as agent_mod
    import ctxmgr
    ctxmgr.install(agent_mod)
    tri_run.main()


if __name__ == "__main__":
    main()
