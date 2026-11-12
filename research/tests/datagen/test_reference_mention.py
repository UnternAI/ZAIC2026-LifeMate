from types import SimpleNamespace

from modules.datagen.checks.episode import reference as R


def test_mode_is_read_from_the_gate_config_and_absent_config_means_default():
    assert R._mode(SimpleNamespace(cfg=SimpleNamespace(reference_mode="mention"))) == "mention"
    assert R._mode(SimpleNamespace(cfg=SimpleNamespace())) is None
    assert R._mode(SimpleNamespace()) is None
