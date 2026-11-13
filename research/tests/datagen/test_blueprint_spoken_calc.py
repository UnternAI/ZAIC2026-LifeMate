from modules.datagen.sources.curriculum.blueprint import ValueRef
from modules.datagen.sources.curriculum.blueprint import _Executor
from modules.datagen.sources.curriculum.calc import calc_value
from modules.datagen.sources.curriculum.calc import calc_value_any


def _calc(expr: str, *, spoken: bool):
    ex = _Executor.__new__(_Executor)
    ex.issues, ex.now = [], NOW
    if spoken:
        ex.spoken = True
    ok, value = ex._calc(ValueRef(kind="calc", expr=expr), DATE_TIME, "calls[0].at")
    return ok, value, [i.code for i in ex.issues]


def test_executor_reads_the_grammar_from_the_runtime_and_defaults_to_iso():
    assert _Executor.spoken is False
