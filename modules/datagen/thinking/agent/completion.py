from __future__ import annotations

from collections.abc import Callable, Sequence
import json
from typing import Annotated, TYPE_CHECKING

from pydantic import Field, model_validator

from modules.datagen.models import Contract

from ..graphs.completion import CompletionObligation, CompletionReview, ReviewStatus
from .base import _unique_object

if TYPE_CHECKING:
    from lmgen.harness.backends import Decision, TeacherBackend
    from lmgen.schemas.work import RoundCapture, Turn


_ResultIndex = Annotated[int, Field(strict=True, ge=0)]
