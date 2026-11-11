from pathlib import Path
from typing import Literal
import yaml
from pydantic import Field
from modules.datagen.contracts.recipes import CeilingConfig; from modules.datagen.contracts.recipes import UniqueSafeLoader; from modules.datagen.contracts.recipes import teacher_model
from modules.datagen.contracts.jobs import JobPolicy; from modules.datagen.contracts.jobs import JobType; from modules.datagen.contracts.jobs import JobProtocol; from modules.datagen.contracts.jobs import JobProfileAssignment
from modules.datagen.contracts.core import Contract; from modules.datagen.contracts.core import Nonempty; from modules.datagen.contracts.core import canonical_hash


def recipe_data(path):

    from modules.datagen.pipelines.operator import _checked_components
    path = _checked_components(Path(path).absolute())
    if path.stat().st_size > 1024 * 1024:
        raise ValueError('recipe exceeds configuration size bound')
    try:
        return yaml.load(path.read_bytes(), Loader=UniqueSafeLoader)
    except (yaml.YAMLError, RecursionError) as exc:
        raise ValueError('invalid strict recipe') from exc


def is_job_recipe(path):


    from modules.datagen.pipelines.operator import _absolute
    source = _absolute(Path(path).absolute().resolve())
    try:
        raw = yaml.load(source.read_text(), Loader=UniqueSafeLoader)
    except (yaml.YAMLError, RecursionError) as exc:
        raise ValueError('invalid strict recipe') from exc
    return isinstance(raw, dict) and raw.get('recipe_type') == 'supplied_job'


def load_job_recipe(path):
    return JobRecipe.model_validate(recipe_data(path))
