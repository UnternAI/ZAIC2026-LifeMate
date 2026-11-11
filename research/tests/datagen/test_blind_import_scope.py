from pathlib import Path

from modules.datagen.agents import native


def test_blind_lint_checks_the_migrated_modules_instead_of_an_empty_old_glob():
    assert native.PKG.name == "datagen"
    files = {
        str(path.relative_to(native.PKG))
        for pattern in native.BLIND_MODULES
        for path in native.PKG.glob(pattern)
    }
    assert native._REQUIRED_BLIND_MODULES <= files
    assert native.blind_import_violations() == []
