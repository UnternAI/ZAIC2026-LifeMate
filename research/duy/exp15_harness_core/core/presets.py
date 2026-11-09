from __future__ import annotations


V5D = ["--stage", "agent", "--fewshot-k", "0", "--app-block", "--thinking", "--think-budget", "1024",
       "--action-budget", "512", "--speech-verify", "/tmp", "--speech-verify-placebo"]
TRACK = {
    "asr": ["--rules", "v2us"],
    "text": ["--rules", "v2", "--gold-text", "--spoken"],
}

KEEP = ["--keep-reasoning"]

R12 = ["--max-rounds", "12", "--max-calls", "14"]

LOOP = ["--loop-detect", "12,4,512"]

IR = ["--temporal-ir"]

ASR_POST = ["--asr-post", "lam,kem,email,variants"]
PRESETS: dict[str, tuple[list[str], str]] = {
    "v5d": ([], ""),
    "keep": (KEEP, ""),
    "keep_xref": (KEEP + ["--gates", "xref_app"], ""),
    "keep_g3r1": (KEEP, "g3,r1"),
    "keep_checks": (KEEP, "checks"),
    "keep_roles": (KEEP, "checks,g3,r1"),
    "keep_calchint": (KEEP, "calchint"),
    "keep_exp06": (KEEP, "time,asksub"),
    "keep_ctx": (KEEP, "ctx:E+L"),
    "keep_cr": (KEEP, "checks,r1"),
    "keep_r12": (KEEP + R12, ""),
    "keep_loop": (KEEP + LOOP, ""),


    "ship": (KEEP + LOOP, "checks"),

    "v6best": (KEEP + IR, ""),

    "v6ship": (KEEP + IR + LOOP, "checks"),
}
DEFAULT = "keep"

ASR_ONLY = {"v6best": ASR_POST, "v6ship": ASR_POST}


def resolve(preset: str, track: str, roles_override: str | None = None) -> tuple[list[str], str]:
    flags, roles = PRESETS[preset]
    extra = ASR_ONLY.get(preset, []) if track == "asr" else []
    return V5D + TRACK[track] + flags + extra, (roles if roles_override is None else roles_override)
