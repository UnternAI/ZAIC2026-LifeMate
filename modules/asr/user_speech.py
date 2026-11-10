import copy

from asr_runtime.ensemble.user_speech import build, coverage_ok, render


def attach_blocks(sample, hypotheses):
    """hypotheses[audio] = {'main': Gip text, 'alt_whisper': Whisper text}.

    For an already rendered block, set turn['user_speech'] directly instead.
    Does not run ASR, access data, replay history tools, or create environments.
    """
    item = copy.deepcopy(sample)
    turns = [h for h in item.get("history", []) if h.get("role") == "user"] + [item]
    for index, turn in enumerate(turns):
        source = hypotheses[turn["audio"]]
        for key in ("main", "alt_whisper"):
            if not isinstance(source.get(key), str):
                raise ValueError(f"Missing ASR hypothesis {key}")
        block = build({key: source[key] for key in ("main", "alt_whisper")})
        if not coverage_ok(block):
            raise ValueError("ASR alignment lost source tokens")
        turn["user_speech"] = render(block, history=index < len(turns) - 1)
    return item
