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
