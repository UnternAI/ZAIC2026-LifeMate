"""Vòng lặp agent: LLM -> validate -> env.call -> kết quả -> LLM, chạy song song nhiều mẫu để tận dụng batch của vLLM.

Mỗi mẫu dùng đúng một ToolEnv được tạo một lần. Call sai schema KHÔNG được gửi vào env (vì mọi call trong env đều bị tính
vào bài nộp); thay vào đó lỗi được trả lại cho LLM để sửa tham số.
"""
from __future__ import annotations

import json
import time
import traceback
from collections import Counter
from dataclasses import dataclass, field

from .data import allowed_tools, user_audio_paths
from .prompt import dump_result, history_messages, installed_apps_block, system_prompt, tool_specs
SPEECH_TOOL = "speech.verify"
from .toolcall import parse_output


@dataclass
class AgentConfig:
    max_rounds: int = 8
    max_calls: int = 10
    max_schema_errors: int = 3
    max_model_len: int = 16384
    max_new_tokens: int = 512
    result_limit: int = 3000
    fewshot_k: int = 3
    speech_tool: bool = False
    max_verify: int = 2
    max_review: int = 1
    gates: frozenset = frozenset()

    ask_all_required: bool = False
    keep_reasoning: bool = False
    app_block: bool = False
    rules: str = "v1"
    trace_full: bool = False
    rollout_dump: bool = False
    temporal_ir_rule: bool = False

    keep_mode: str = "all"


@dataclass
class Episode:
    item: dict
    env: object
    query: str
    texts: dict
    allowed: list[str]
    messages: list[dict] = field(default_factory=list)
    done: bool = False
    rounds: int = 0
    n_calls: int = 0
    schema_errors: int = 0
    n_verify: int = 0
    seen: dict = field(default_factory=dict)
    hint_state: dict = field(default_factory=dict)
    hypo_state: dict = field(default_factory=dict)
    plan: dict | None = None
    writes: list = field(default_factory=list)
    n_review: int = 0
    evidence: str = ""
    xref_blocked: set = field(default_factory=set)
    ctx_evidence: str = ""
    app_evidence: dict = field(default_factory=dict)
    n_xref_app: int = 0
    argfix_state: dict = field(default_factory=dict)
    arg_fixes: list = field(default_factory=list)
    error: str | None = None
    level: int = 0
    llm_s: float = 0.0
    prompt_s: float = 0.0
    prompt_tokens: int = 0
    trace_rounds: list = field(default_factory=list)
    rollout: list = field(default_factory=list)


class Agent:
    def __init__(self, llm, catalog: dict[str, dict], cfg: AgentConfig, bank=None, exclude_self: bool = False,
                 verifier=None, hinter=None, plans=None, hypo=None, argfix=None):

        self.llm, self.catalog, self.cfg, self.bank, self.exclude_self = llm, catalog, cfg, bank, exclude_self
        self.verifier, self.hinter, self.plans, self.hypo, self.argfix = verifier, hinter, plans or {}, hypo, argfix


    def messages(self, ep: Episode, level: int = 0) -> tuple[list[dict], list[dict]]:
        """(messages, tools) đưa vào chat template ở mức nén `level` (0 = đầy đủ)."""
        limit = self.cfg.result_limit if level < 2 else 600
        examples = ""
        apps = installed_apps_block(self.catalog, ep.allowed) if self.cfg.app_block else ""
        sysc = system_prompt(ep.item, examples, apps, self.cfg.rules)
        if self.cfg.temporal_ir_rule:
            from modules.agent.v9.temporal_ir import IR_RULE
            sysc += IR_RULE
        msgs = [{"role": "system", "content": sysc}]
        msgs += history_messages(ep.item, ep.texts, limit)
        cur = [m if m["role"] != "tool" or level < 2 else {**m, "content": m["content"][:limit]} for m in ep.messages]
        if self.cfg.keep_reasoning and self.cfg.keep_mode == "firstlast":
            asst = [k for k, m in enumerate(cur) if m["role"] == "assistant"]
            for k in asst[1:-1]:
                cur[k] = {**cur[k], "reasoning_content": ""}
        msgs += cur
        return msgs, tool_specs(self.catalog, ep.allowed, compact=level >= 3)

    def _render(self, ep: Episode) -> str | None:
        """Render prompt; nếu vượt context thì nén dần: bỏ few-shot -> rút gọn tool result -> rút gọn schema."""
        budget = self.cfg.max_model_len - self.cfg.max_new_tokens
        while ep.level <= 3:
            prompt = self.llm.render(*self.messages(ep, ep.level))
            ep.prompt_tokens = self.llm.count_tokens(prompt)
            if ep.prompt_tokens <= budget:
                return prompt
            ep.level += 1
        return None

    def start(self, item: dict, env, texts: dict) -> Episode:
        missing = [p for p in user_audio_paths(item) if p not in texts or not isinstance(texts[p], str)]
        if missing:
            raise ValueError(f"missing/invalid ASR transcripts for sample {item['id']}: {len(missing)} audio files")
        query = texts[item["audio"]]
        allowed = allowed_tools(item) + ([SPEECH_TOOL] if self.cfg.speech_tool else [])
        ep = Episode(item=item, env=env, query=query, texts=texts, allowed=allowed, plan=self.plans.get(item["id"]))
        if "reread" in self.cfg.gates:
            for h in item.get("history", []):
                if h.get("role") != "assistant":
                    continue
                for c, r in zip(h.get("tool_calls") or [], h.get("tool_results") or []):
                    self._remember(ep, c["name"], c.get("arguments") or {}, r)
        if "xref" in self.cfg.gates or self.argfix is not None:
            ep.evidence = json.dumps([item.get("context"), item.get("history")], ensure_ascii=False)
        if "xref_app" in self.cfg.gates:
            hist = item.get("history") or []
            ep.ctx_evidence = json.dumps([item.get("context"), [{k: v for k, v in h.items() if k != "tool_results"} for h in hist]], ensure_ascii=False)
            for h in hist:
                if h.get("role") == "assistant":
                    for c, r in zip(h.get("tool_calls") or [], h.get("tool_results") or []):
                        self._add_app_evidence(ep, c["name"], r)
        block =self.hinter.user_block(item, query, ep.hint_state) if self.hinter is not None else ""
        ep.messages.append({"role": "user", "content": query + ("\n\n" + block if block else "")})
        return ep


    def _remember(self, ep: Episode, name: str, args: dict, result) -> None:
        """Ghi read vào bộ nhớ read; write vào một app thì quên các read của app đó (state đã đổi)."""
        app, k = name.split(".")[0], self.catalog.get(name, {}).get("kind")
        if k == "read":
            ep.seen[name + json.dumps(args, sort_keys=True, ensure_ascii=False)] = result
        elif k == "write":
            ep.seen = {key: v for key, v in ep.seen.items() if key.split(".")[0] != app}

    def _fix_ask(self, args: dict) -> dict:
        """Schema names only. Does not drop names that look derivable.

        ask_all_required keeps required names the model listed. If that filter
        leaves nothing, fall back to valid[:1] (may be an optional name). A model
        that sends params [] still submits [] (same as the flag-off path).
        """
        tool, ps = args.get("tool_name"), args.get("params")
        schema = (self.catalog.get(tool, {}).get("parameters") or {})
        props = schema.get("properties") or {}
        required = schema.get("required") or []
        if not props or not isinstance(ps, list):
            return args
        valid = [p for p in ps if p in props] or list(ps)
        if not self.cfg.ask_all_required:
            return {**args, "params": valid[:1]}
        keep = valid
        if required:
            req = set(required)
            keep = [p for p in keep if p in req]
        if not keep:
            keep = valid[:1]
        return {**args, "params": keep}

    def _unseen_ref(self, ep: Episode, name: str, args: dict) -> str | None:

        props = (self.catalog.get(name, {}).get("parameters") or {}).get("properties") or {}
        for k, v in args.items():
            if "x-ref" not in props.get(k, {}):
                continue
            for vv in (v if isinstance(v, list) else [v]):
                if json.dumps(vv, ensure_ascii=False) not in ep.evidence:
                    return f"{k}={json.dumps(vv, ensure_ascii=False)}"
        return None

    @staticmethod
    def _add_app_evidence(ep: Episode, name: str, result) -> None:
        app = name.split(".")[0]
        ep.app_evidence[app] = ep.app_evidence.get(app, "") + json.dumps(result, ensure_ascii=False)

    def _wrong_app_ref(self, ep: Episode, name: str, args: dict) -> str | None:

        props = (self.catalog.get(name, {}).get("parameters") or {}).get("properties") or {}
        for k, v in args.items():
            xr = props.get(k, {}).get("x-ref")
            if not xr:
                continue
            app = str(xr).split(".")[0]
            for vv in (v if isinstance(v, list) else [v]):
                s = json.dumps(vv, ensure_ascii=False)
                if s not in ep.ctx_evidence and s not in ep.app_evidence.get(app, ""):
                    return (f"CHƯA THỰC THI — giá trị của {k} phải lấy từ kết quả một tool đọc của app {app}, "
                            f"nhưng chưa có kết quả nào của {app} chứa giá trị này. Gọi tool đọc phù hợp của {app} rồi dùng ID trong kết quả đó.")
        return None


    def _review_msg(self, ep: Episode, reason: str, head: str = "CHƯA THỰC THI — kiểm tra lại") -> str:
        p = ep.plan
        ep.n_review += 1
        return (f"{head}: một bộ phân tích độc lập (có thể sai) dự đoán hành vi = {p['behaviour']}, "
                f"thao tác ghi cần làm = {p['writes'] or 'không có'}. {reason} Đọc lại câu yêu cầu và kết quả tool rồi quyết định; "
                "nếu vẫn chắc chắn thì gọi lại đúng lời gọi đó.")

    def _review_call(self, ep: Episode, name: str) -> str | None:
        if ep.plan is None or ep.n_review >= self.cfg.max_review:
            return None
        if ep.plan["behaviour"] == "empty" and not ep.n_calls:
            return self._review_msg(ep, "Bộ phân tích cho rằng câu này không cần gọi tool nào.")
        if name == "sys.ask_missing_info" and ep.plan["behaviour"] == "act":
            return self._review_msg(ep, "Bộ phân tích cho rằng đã đủ thông tin để thực hiện, không cần hỏi lại.")
        left = Counter(ep.plan["writes"]) - Counter(ep.writes)
        if self.catalog.get(name, {}).get("kind") == "write" and not left[name]:
            return self._review_msg(ep, f"Bộ phân tích không thấy cần thao tác {name}.")
        return None

    def _review_final(self, ep: Episode) -> str | None:
        if ep.plan is None or ep.n_review >= self.cfg.max_review:
            return None
        left = list((Counter(ep.plan["writes"]) - Counter(ep.writes)).elements())
        head = "Kiểm tra lại trước khi kết thúc"
        if left:
            return self._review_msg(ep, f"Chưa thực hiện: {left}.", head)
        if ep.plan["behaviour"] == "ask":
            return self._review_msg(ep, "Bộ phân tích cho rằng còn thiếu thông tin, cần hỏi lại người dùng.", head)
        return None


    def _step(self, ep: Episode, output: str) -> None:
        ep.rounds += 1
        extra = {}
        if "</think>" in output and "<think>" not in output.split("</think>", 1)[0]:

            think, output = output.split("</think>", 1)
            if self.cfg.keep_reasoning:
                extra = {"reasoning_content": think.strip()}
        calls, content = parse_output(output, self.catalog)
        if not calls:
            ep.messages.append({"role": "assistant", "content": content, **extra})
            msg = self._review_final(ep)
            if msg and ep.rounds < self.cfg.max_rounds + ep.n_review:
                ep.messages.append({"role": "user", "content": msg})
                return
            ep.done = True
            return
        ep.messages.append({"role": "assistant", "content": content, **extra, "tool_calls": [
            {"type": "function", "function": {"name": n, "arguments": a}} for n, a in calls]})
        held = False
        for name, args in calls:
            if ep.done:
                break

            is_read = self.catalog.get(name, {}).get("kind") == "read"
            key = name + json.dumps(args, sort_keys=True, ensure_ascii=False)
            if held:
                result = {"ok": False, "error": "CHƯA THỰC THI — đang chờ kiểm tra lại lời gọi trước."}
            elif name == SPEECH_TOOL and self.cfg.speech_tool:
                ep.n_verify += 1
                if ep.n_verify > self.cfg.max_verify or self.verifier is None:
                    result = {"ok": False, "error": "Đã dùng hết lượt speech.verify; tiếp tục với transcript hiện có."}
                else:
                    result = self.verifier(ep, args)
            elif is_read and key in ep.seen:
                result = {"ok": True, "note": "Lời gọi này đã thực hiện trước đó, không gọi lại.", "previous_result": ep.seen[key]}
            else:
                if name == "sys.ask_missing_info" and "ask" in self.cfg.gates and isinstance(args, dict):
                    args = self._fix_ask(args)
                if self.argfix is not None and self.catalog.get(name, {}).get("kind") == "write":
                    args, log = self.argfix.fix(ep.item, ep.query, self.catalog[name], args, ep.evidence, ep.argfix_state)
                    ep.arg_fixes += [{**x, "tool": name} for x in log]
                v = ep.env.validate(name, args)
                ref, app_msg = None, None
                if v["ok"] and "xref" in self.cfg.gates and self.catalog.get(name, {}).get("kind") == "write":
                    ref = self._unseen_ref(ep, name, args)
                    if ref and key in ep.xref_blocked:
                        ref = None
                if v["ok"] and not ref and "xref_app" in self.cfg.gates and self.catalog.get(name, {}).get("kind") == "write" \
                        and key not in ep.xref_blocked:
                    app_msg = self._wrong_app_ref(ep, name, args)
                if ref:
                    ep.xref_blocked.add(key)
                    result = {"ok": False, "error": f"CHƯA THỰC THI — {ref} chưa từng xuất hiện trong dữ liệu đã đọc. "
                                                    "Gọi tool đọc để lấy giá trị đúng trước khi ghi."}
                elif app_msg:
                    ep.xref_blocked.add(key)
                    ep.n_xref_app += 1
                    result = {"ok": False, "error": app_msg}
                elif not v["ok"]:
                    ep.schema_errors += 1
                    result = {"ok": False, "error": f"CHƯA THỰC THI — sai schema: {v['error']}. Sửa tham số theo schema hoặc bỏ qua."}
                    if ep.schema_errors >= self.cfg.max_schema_errors:
                        ep.done = True
                elif msg := self._review_call(ep, name):
                    result, held = {"ok": False, "error": msg}, True
                else:
                    result = ep.env.call(name, args)
                    ep.n_calls += 1
                    if is_read:
                        ep.seen[key] = result
                    elif self.catalog.get(name, {}).get("kind") == "write":
                        ep.writes.append(name)
                        if "reread" in self.cfg.gates:
                            self._remember(ep, name, args, result)
                    if "xref" in self.cfg.gates or self.argfix is not None:
                        ep.evidence += json.dumps(result, ensure_ascii=False)
                    if "xref_app" in self.cfg.gates:
                        self._add_app_evidence(ep, name, result)
                    if name == "sys.ask_missing_info" or ep.n_calls >= self.cfg.max_calls:
                        ep.done = True
            content = dump_result(result, self.cfg.result_limit)
            if self.hinter is not None and is_read and not held:
                block = self.hinter.tool_block(ep.query, result, ep.hint_state)
                content += "\n\n" + block if block else ""
            if self.hypo is not None and is_read and not held and not (isinstance(result, dict) and result.get("ok") is False):
                block = self.hypo.tool_block(ep.item, ep.query, result, ep.hypo_state)
                content += "\n\n" + block if block else ""
            ep.messages.append({"role": "tool", "content": content})
        if ep.rounds >= self.cfg.max_rounds + ep.n_review:
            ep.done = True


    def run(self, episodes: list[Episode], batch_size: int = 64, log_every: int = 1) -> None:
        t0, it = time.time(), 0
        while True:
            active = [e for e in episodes if not e.done]
            if not active:
                break
            it += 1
            for i in range(0, len(active), batch_size):
                batch, prompts = [], []
                for ep in active[i:i + batch_size]:
                    tp = time.perf_counter()
                    try:
                        p = self._render(ep)
                    except Exception as exc:
                        ep.error, ep.done = f"render: {exc!r}", True
                        continue
                    finally:
                        ep.prompt_s += time.perf_counter() - tp
                    if p is None:
                        ep.error, ep.done = "prompt vượt context", True
                        continue
                    batch.append(ep)
                    prompts.append(p)
                if not batch:
                    continue
                tb = time.perf_counter()
                outs = self.llm.generate(prompts, batch)
                dt_batch = time.perf_counter() - tb
                pieces = getattr(self.llm, "last_pieces", None) if self.cfg.rollout_dump else None
                if self.cfg.rollout_dump and (pieces is None or len(pieces) != len(prompts)):
                    raise RuntimeError("rollout_dump cần BudgetForcing(record=True) trên backend remote")
                for j, (ep, p, out) in enumerate(zip(batch, prompts, outs)):
                    if pieces is not None:
                        ep.rollout.append({"round": ep.rounds + 1, "prompt": p, "pieces": pieces[j]})
                    n0 = len(ep.messages)
                    try:
                        self._step(ep, out)
                    except Exception:
                        ep.error, ep.done = traceback.format_exc(limit=2), True
                    if self.cfg.trace_full:
                        ep.trace_rounds.append({"round": ep.rounds, "level": ep.level, "prompt_tokens": ep.prompt_tokens,
                                                "prompt": p, "output": out, "new_messages": ep.messages[n0:],
                                                "batch_s": round(dt_batch, 3), "batch_size": len(batch)})
                dt = time.perf_counter() - tb
                for ep in batch:
                    ep.llm_s += dt
            if log_every and it % log_every == 0:
                print(f"[agent] vòng {it}: còn {sum(not e.done for e in episodes)}/{len(episodes)} mẫu ({time.time() - t0:.0f}s)")
