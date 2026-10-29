from __future__ import annotations

import sys

import gs_common

import g4_r3_0_incr_replay as replay


def main():
    argv = sys.argv[1:]
    mode = "none"
    if "--degrade" in argv:
        i = argv.index("--degrade")
        mode = argv[i + 1]
        del argv[i:i + 2]
    if argv and argv[0] == "--":
        argv = argv[1:]
    replay.base_replay.patch_samples(mode)
    sys.argv = ["eval_gs.py"] + argv
    import eval_gs
    eval_gs.main()


if __name__ == "__main__":
    main()
