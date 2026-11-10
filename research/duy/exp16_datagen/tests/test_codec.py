import pytest

from lmgen.providers.codec import ToolNameCodec


def test_bijection_and_wire_names():
    c = ToolNameCodec(["a.b", "a.c", "sys.ask_missing_info"])
    for n in ("a.b", "a.c", "sys.ask_missing_info"):
        assert "." not in c.to_wire(n) and c.to_real(c.to_wire(n)) == n
    assert c.to_wire("a.b") == "a__b"
    assert c.wire_names() == {"a__b", "a__c", "sys__ask_missing_info"}
    assert dict(c.name_map())["a.c"] == "a__c"


def test_unknown_wire_name_still_decodes():
    assert ToolNameCodec(["a.b"]).to_real("x__y") == "x.y"
