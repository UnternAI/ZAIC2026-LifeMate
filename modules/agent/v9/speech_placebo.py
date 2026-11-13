from __future__ import annotations

import unicodedata

from .textnorm import norm

SPEECH_TOOL = "speech.verify"
SPEECH_SPEC = {
    "name": SPEECH_TOOL, "kind": "meta",
    "description": ("Nghe lại audio câu yêu cầu cuối của người dùng để kiểm tra chỗ nhận dạng giọng nói có thể đã nghe sai: "
                    "candidates = tên lấy từ kết quả tool đọc; fixes = cụm trong transcript nghi nghe nhầm (vô nghĩa với các app "
                    "đã cài) kèm cụm đúng đề xuất, phát âm gần giống. Không đổi dữ liệu app và không tính là lượt gọi app."),
    "returns": ("transcript đã xác minh, changed, heard (ứng viên nghe thấy), fixes[].decision: audio_ung_ho (nhận) / "
                "dong_am (audio không phân biệt được, tự quyết theo ngữ nghĩa) / audio_phan_doi (giữ nguyên)"),
    "parameters": {"type": "object", "properties": {
        "candidates": {"type": "array", "items": {"type": "string"},
                       "description": "tối đa 10 tên/cụm từ ứng viên, chép nguyên từ kết quả tool"},
        "fixes": {"type": "array", "description": "tối đa 3 cụm sửa đề xuất",
                  "items": {"type": "object", "properties": {"from": {"type": "string"}, "to": {"type": "string"}},
                            "required": ["from", "to"]}}}, "required": []},
}
FIX_TAU = 6.0
MAX_FIXES = 3
_TONES = {"̀": "2", "́": "1", "̃": "4", "̉": "3", "̣": "5"}
ENT_KEYS = {"name", "title", "room", "rooms", "location", "station", "provider", "bank", "members", "label", "place",
            "contact_name", "display_name", "device_name", "restaurant", "playlist", "artist", "album", "show", "channel",
            "course", "store", "brand", "relation"}
MAX_CANDIDATES = 10


def _expand(s: str) -> list[str]:

    toks, skip = [], False
    for t in s.split():
        if any(c.isdigit() for c in t):
            skip = True
            continue
        if skip:
            skip = False
            if len(t) <= 4:
                continue
        toks.append(t)
    w = norm(" ".join(toks))
    if not w or len(w) > 8:
        return []
    return [" ".join(w)] + [" ".join(w[:k]) for k in (2, 3) if len(w) > k] + ([" ".join(w[-2:])] if len(w) > 2 else [])


def _fold(s: str) -> list[str]:
    t = unicodedata.normalize("NFD", s.lower()).replace("đ", "d")
    return "".join(c for c in t if not unicodedata.combining(c)).split()


def _contains(words: list[str], phrase: list[str]) -> bool:
    n = len(phrase)
    return n > 0 and any(words[i:i + n] == phrase for i in range(len(words) - n + 1))


def placebo_result(plain: str, candidates=None, fixes=None) -> dict:
    """Đối chứng: cùng định dạng kết quả nhưng KHÔNG nghe lại audio (transcript giữ nguyên, heard tính trên transcript gốc)."""
    plain_n = " ".join(norm(plain))
    cands = [" ".join(c.split()) for c in (candidates or []) if isinstance(c, str) and c.strip()][:MAX_CANDIDATES]
    words = _fold(plain_n)
    res = {"ok": True, "transcript": plain_n, "changed": False,
           "heard": [c for c in cands if any(_contains(words, _fold(w)) for w in _expand(c))]}
    if fixes:
        res["fixes"] = [{"from": f.get("from"), "to": f.get("to"), "decision": "audio_phan_doi"}
                        for f in fixes[:MAX_FIXES] if isinstance(f, dict)]
    return res
