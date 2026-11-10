from pathlib import Path
from typing import Literal
import yaml
from pydantic import Field
from .config import CeilingConfig, UniqueSafeLoader, teacher_model
from .job_models import JobPolicy, JobType, JobProtocol, JobProfileAssignment
from .models import Contract, Nonempty, canonical_hash


def recipe_data(path):

    from .operator import _checked_components
    path = _checked_components(Path(path).absolute())
    if path.stat().st_size > 1024 * 1024:
        raise ValueError('recipe exceeds configuration size bound')
    try:
        return yaml.load(path.read_bytes(), Loader=UniqueSafeLoader)
    except (yaml.YAMLError, RecursionError) as exc:
        raise ValueError('invalid strict recipe') from exc


def is_job_recipe(path):


    from .operator import _absolute
    source = _absolute(Path(path).absolute().resolve())
    try:
        raw = yaml.load(source.read_text(), Loader=UniqueSafeLoader)
    except (yaml.YAMLError, RecursionError) as exc:
        raise ValueError('invalid strict recipe') from exc
    return isinstance(raw, dict) and raw.get('recipe_type') == 'supplied_job'


def load_job_recipe(path):
    return JobRecipe.model_validate(recipe_data(path))
