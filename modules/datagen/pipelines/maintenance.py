import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path

from modules.datagen.contracts.maintenance import NativeOperation


def _service(operation):
    from modules.datagen.pipelines.operations import (
        doctor,
        status,
        report,
        parity,
        fit_noise,
        student_rollout,
        rescue,
        probe,
        export,
        release,
        pack,
    )

    return {
        NativeOperation.READINESS: doctor.run,
        NativeOperation.STATUS: status.run,
        NativeOperation.REPORT: report.run,
        NativeOperation.PARITY: parity.run,
        NativeOperation.FIT_NOISE: fit_noise.run,
        NativeOperation.STUDENT_ROLLOUT: student_rollout.run,
        NativeOperation.RESCUE: rescue.run,
        NativeOperation.PROBE: probe.run,
        NativeOperation.EXPORT: export.run,
        NativeOperation.RELEASE: release.run,
        NativeOperation.PACK: pack.run,
    }[operation]


OVERRIDES_LAYER = "operation-config-overrides.yaml"


def _config_files(recipe, out):

    files = list(recipe.config_files)
    if not recipe.config_overrides:
        return files
    from modules.datagen.runtime.configuration import load_config

    load_config(*files, overrides=dict(recipe.config_overrides))
    layer = Path(out) / OVERRIDES_LAYER
    layer.parent.mkdir(parents=True, exist_ok=True)
    layer.write_text(
        json.dumps(recipe.config_overrides, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n"
    )
    return [*files, layer]
