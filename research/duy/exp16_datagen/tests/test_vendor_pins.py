import sys
from pathlib import Path

from _harness_fakes import need_pins
from lmgen import pins
from lmgen.harness.adapter import final_text, vendored


def test_lifemate_closure_is_pinned_and_loaded_from_the_tri_checkout():
    need_pins()
    vendored()
    path_before = list(sys.path)
    final_text()
    assert sys.path == path_before
    src = (pins.tri_root() / pins.TRI_SRC).resolve()
    pinned = {pins.resolve(p).resolve() for p in pins.load_pins().files}
    loaded = {name: Path(m.__file__).resolve() for name, m in sys.modules.items()
              if (name == "lifemate" or name.startswith("lifemate.") or name == "prepare_sft") and m.__file__}
    assert {"lifemate", "lifemate.agent", "lifemate.prompt", "lifemate.toolcall", "prepare_sft"} <= set(loaded)
    assert all(src in f.parents for f in loaded.values())
    assert set(loaded.values()) <= pinned, sorted(map(str, set(loaded.values()) - pinned))
