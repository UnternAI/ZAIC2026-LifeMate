from collections import Counter
import importlib.metadata

from modules.asr.contextual import select_hotwords
from modules.asr.pipeline import inference_item
from modules.asr.textnorm import DIG, norm
from .cohort import assert_disjoint, validate_ids


def token_edits(reference, prediction):

    from rapidfuzz.distance import Levenshtein
    reference, prediction = norm(reference), norm(prediction)
    return [dict(operation=tag, reference_index=src, prediction_index=dst,
                 reference=reference[src] if tag != 'insert' else None,
                 prediction=prediction[dst] if tag != 'delete' else None)
            for tag, src, dst in Levenshtein.editops(reference, prediction)]


def context_token_sets(row):
    groups = {name: set() for name in list(CATEGORIES)[:3]}
    for candidate in select_hotwords(inference_item(row)).candidates:
        if candidate.reason != 'eligible':
            continue
        group = ('profile_entities' if candidate.source == 'profile' else
                 'assistant_context_entities' if candidate.source.startswith('assistant_') else
                 'structured_context_entities')
        groups[group].update(norm(candidate.text))
    return groups


def categorize(edit, groups):
    tokens = {edit['reference'], edit['prediction']} - {None}
    for group, context_tokens in groups.items():
        if tokens & context_tokens:
            return group
    if any(any(ch.isdigit() for ch in token) or token in NUMBER_WORDS for token in tokens):
        return 'numeric_expressions'
    return 'context_absent_substitutions' if edit['operation'] == 'replace' else 'token_boundary_errors'
