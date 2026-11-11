from modules.datagen.evaluation.enrichment_ab import (
    LookLedger,
    Policy,
    StepOutcome,
    compare,
    mcnemar_exact,
)


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    assert (
        round(mcnemar_exact(2, 15), 4) == 0.0023
    )
    assert mcnemar_exact(5, 7) > 0.5
