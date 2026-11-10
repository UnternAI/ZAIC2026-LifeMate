from types import SimpleNamespace

from gates_fixtures import act_case, act_rollout, make_ctx

from lmgen.gates import construct
from lmgen.schemas.work import Gold


class Deny:
    def __init__(self, bad):
        self.bad = set(bad)

    def hit(self, name):
        return name in self.bad


def test_denylist_only_reports_indexes_never_names(tmp_path):
    case = act_case()
    assert construct.denylist_gate(case, act_rollout(), make_ctx(tmp_path)).reason_codes == ("no_denylist",)
    ok = construct.denylist_gate(case, act_rollout(), make_ctx(tmp_path, deny=Deny([])))
    assert ok.status == "pass"
    bad = construct.denylist_gate(case, act_rollout(), make_ctx(tmp_path, deny=Deny(["sms.send"])))
    assert bad.status == "fail" and all(c.startswith("denied:") and "sms" not in c for c in bad.reason_codes)


def author(ctx, construction):
    return act_case(author_sha=ctx.blobs.put({"construction": construction}, "author").sha256)
