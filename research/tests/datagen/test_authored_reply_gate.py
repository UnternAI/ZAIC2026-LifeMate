import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from authored_reply_gate import check_reply, context_text, explain, readings


def reasons(reply, context="", tool_names=(), kind="stop"):
    return explain(reply, context, tool_names, kind)["reasons"]


def test_kim_ma_reply_passes():
    assert reasons(KIM_MA, KIM_MA_CTX, TOOLS) == []


def test_huy_reply_passes():
    assert reasons(HUY, HUY_CTX, TOOLS) == []


def test_wallet_reply_passes():
    assert reasons(WALLET, WALLET_CTX, TOOLS) == []


def test_thanh_cong_reply_passes():
    assert reasons(THANH_CONG, THANH_CONG_CTX, TOOLS) == []


def test_xong_reply_passes():
    result = explain(XONG, XONG_CTX, TOOLS)
    assert result["reasons"] == []
    assert {"has_digit", "has_clock"} <= set(result["flags"])


def test_no_call_reply_passes_with_an_empty_context():
    assert reasons(NO_CALL, "", (), "no_call") == []


def test_empty():
    assert explain("   \n", "")["reasons"] == ["empty"]


def test_check_reply_is_explain():
    result = explain(HUY, "")
    assert check_reply(HUY, "") == (result["reasons"], result["flags"])
