from __future__ import annotations

import json
from collections import Counter

from rows import REPO, load_capture, load_tokenizer, load_v5d, matched_rounds

O = REPO / "outputs" / "duy_exp12"


def main() -> None:
    tok = load_tokenizer()
    v5d = load_v5d()
    used, st = set(), Counter()
    with open(O / "row_map.jsonl", "w", encoding="utf-8") as f:
        for track in ("text", "asr"):
            for sid, rec in load_capture(O / f"all_{track}_msgs.jsonl").items():
                for i, rd, row in matched_rounds(tok, rec, track, v5d):
                    if row is None:
                        st[(track, "round_without_row")] += 1
                        continue
                    key = (row["id"], track, __import__("rows").sha(row["segments"][0][0]))
                    used.add(key)
                    st[(track, "row_matched")] += 1
                    f.write(json.dumps({"id": sid, "track": track, "round": i, "sha": key[2]}) + "\n")
    for key in v5d:
        if key not in used:
            st[(key[1], "row_unmatched")] += 1
    print(json.dumps({f"{a}:{b}": n for (a, b), n in sorted(st.items())}, indent=1))


if __name__ == "__main__":
    main()
