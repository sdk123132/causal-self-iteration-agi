"""0864/0866 契约测试（先契约后实现，红→绿）。

全部离线：不读取凭据、不出网、不调用外部模型。
冻结依据：docs/0866 §1.4/§2/§4（V5 任务图、双哈希、8 成员闭包、
显式标签 body、解析层只查语法、RAND 采样分布、LLM 存档包装）。
"""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
AUTO = ROOT / "logs" / "automation"
if str(AUTO) not in sys.path:
    sys.path.insert(0, str(AUTO))

from causal_rsi.ir.expr import If, Lit, Op, Var, expr_from_dict, expr_to_dict  # noqa: E402
from causal_rsi.ir.graph import CausalIR  # noqa: E402
from causal_rsi.modify import ast_shape  # noqa: E402
from causal_rsi.modify import llm_propose  # noqa: E402
from causal_rsi.modify import loop as loop_mod  # noqa: E402
from causal_rsi.modify import replay as replay_mod  # noqa: E402
from causal_rsi.modify.detect import detect  # noqa: E402
from causal_rsi.modify.evidence import Evidence  # noqa: E402
from causal_rsi.modify.loop import self_modify_once  # noqa: E402
from causal_rsi.modify.propose import CandidatePatch, propose  # noqa: E402
from causal_rsi.modify.rule import _EXECUTABLE_META_V5  # noqa: E402
from causal_rsi.modify.validate import ValidationConfig  # noqa: E402

PROBES = {"probe_a": {"r": 3}, "probe_b": {"r": 4}}
CONFIG = ValidationConfig(24, 19, 10)
# 0866 §1.1 冻结 6 族×2 任务表（t, u, y1, k1=-6t, k2=-12t）
FAMILIES = (
    ("Q3-F1", 367, -6, 1, -2202, -4404),
    ("Q3-F2", 373, -6, 2, -2238, -4476),
    ("Q3-F3", 379, -6, 3, -2274, -4548),
    ("Q3-F4", 383, -12, 1, -2298, -4596),
    ("Q3-F5", 389, -12, 2, -2334, -4668),
    ("Q3-F6", 397, -12, 3, -2382, -4764),
)


def _lit(v):
    return {"type": "lit", "value": v}


def _var(n):
    return {"type": "var", "name": n}


def _op(n, *a):
    return {"type": "op", "op": n, "args": list(a)}


def _r3(x="r"):
    return _op("mul", _op("mul", _var(x), _var(x)), _var(x))


def _r4(x="r"):
    return _op("mul", _op("mul", _op("mul", _var(x), _var(x)), _var(x)), _var(x))


def truth_body(t, u, y1):
    return _op("add", _op("add", _op("mul", _lit(t), _r4()),
                          _op("mul", _lit(u), _r3())), _lit(y1))


def wrong_body(k, y1):
    return _op("add", _op("mul", _var("r"), _lit(k)), _lit(y1))


def _node(nid, inputs, body):
    return {"nid": nid, "kind": "variable", "inputs": inputs, "body": body, "meta": {}}


def build_task_graphs(t, u, y1, k):
    """0866 §1.4：真图无 propose 节点；误图加 V5 propose 规则节点（三臂共用）。"""
    true = CausalIR.from_dict({"nodes": [
        _node("r", [], _lit(0)), _node("m", ["r"], truth_body(t, u, y1)),
        _node("y", ["m"], _op("add", _var("m"), _lit(3))),
    ]})
    wrong = CausalIR.from_dict({"nodes": [
        _node("r", [], _lit(0)), _node("m", ["r"], wrong_body(k, y1)),
        _node("y", ["m"], _op("add", _var("m"), _lit(3))),
        {"nid": "propose", "kind": "rule", "inputs": [],
         "body": _lit("counterexample_offset,affine_fit"),
         "meta": dict(_EXECUTABLE_META_V5)},
    ]})
    return true, wrong


def task_evidence(task_id, wrong, y1, y2):
    """证据由冻结参数解析构造（契约测试零 env；科学 run 由驱动实测核验）。"""
    base = task_id.lower().replace("-", "_")
    hist = Evidence(base + "h", "history", {"r": 0}, {"r": 0, "m": y1, "y": y1 + 3})
    counter = Evidence(base + "c", "counterexample", {"r": -2},
                       {"r": -2, "m": y2, "y": y2 + 3})
    return hist, counter


def all_tasks():
    for fid, t, u, y1, k1, k2 in FAMILIES:
        y2 = 16 * t - 8 * u + y1
        for ti, k in ((1, k1), (2, k2)):
            tid = f"{fid}-T{ti}"
            true, wrong = build_task_graphs(t, u, y1, k)
            hist, counter = task_evidence(tid, wrong, y1, y2)
            yield tid, fid, true, wrong, hist, counter


# ---------------------------------------------------------------- 默认路径守卫

def test_default_bindings_unchanged():
    assert loop_mod._propose_fn is propose
    assert replay_mod._propose_fn is propose


def test_default_self_modify_disabled():
    _, _, _, wrong, hist, counter = next(all_tasks())
    trace = self_modify_once(wrong, (hist, counter), PROBES)
    assert trace.status == "disabled"
    assert trace.candidates == ()


def test_v5_wrong_graph_default_propose_two_candidates():
    """0866 §1.4 契约：V5 误图上默认 propose() 恰返回两候选且闭包内（A1 红态）。"""
    for tid, fid, true, wrong, hist, counter in all_tasks():
        gaps = detect(wrong, (hist, counter))
        assert len(gaps) == 1 and gaps[0].target == "m", tid
        cands = propose(wrong, gaps, (hist, counter))
        assert [c.candidate_id for c in cands] == ["counterexample_offset", "affine_fit"], tid
        for c in cands:
            assert ast_shape.closure_hash(c.body) in ast_shape.whitelist_shape_closure(), tid


def test_default_propose_output_byte_stable():
    """propose() 默认输出逐字节不变（重复调用 canonical JSON 一致）。"""
    tid, fid, true, wrong, hist, counter = next(all_tasks())
    gaps = detect(wrong, (hist, counter))
    first = tuple(c.to_json() for c in propose(wrong, gaps, (hist, counter)))
    second = tuple(c.to_json() for c in propose(wrong, gaps, (hist, counter)))
    assert first == second


# ---------------------------------------------------------------- 形状哈希

def test_shape_hash_literal_invariant():
    a = Op("add", (Var("r"), Lit(5)))
    b = Op("add", (Var("r"), Lit(-7)))
    assert ast_shape.shape_hash(a) == ast_shape.shape_hash(b)


def test_shape_hash_varname_invariant():
    a = Op("add", (Var("r"), Lit(5)))
    b = Op("add", (Var("z"), Lit(5)))
    assert ast_shape.shape_hash(a) == ast_shape.shape_hash(b)


def test_shape_hash_structure_sensitive():
    a = Op("add", (Op("mul", (Var("r"), Lit(2))), Lit(1)))
    b = Op("add", (Var("r"), Lit(1)))
    assert ast_shape.shape_hash(a) != ast_shape.shape_hash(b)
    c = Op("mul", (Lit(2), Op("mul", (Var("r"), Var("r")))))
    d = Op("mul", (Op("mul", (Var("r"), Var("r"))), Lit(2)))
    assert ast_shape.shape_hash(c) != ast_shape.shape_hash(d)


def test_threshold_sensitive_only_shape_hash():
    branch = Op("add", (Op("mul", (Var("x"), Lit(1))), Lit(0)))
    a = If(Op("lt", (Var("x"), Lit(1))), branch, branch)
    b = If(Op("lt", (Var("x"), Lit(2))), branch, branch)
    assert ast_shape.shape_hash(a) != ast_shape.shape_hash(b)
    assert ast_shape.closure_hash(a) == ast_shape.closure_hash(b)
    closure = ast_shape.whitelist_shape_closure()
    assert ast_shape.closure_hash(a) in closure
    assert ast_shape.closure_hash(b) in closure


def _pow(v, n):
    e = v
    for _ in range(n - 1):
        e = Op("mul", (e, v))
    return e


def test_closure_eight_members_and_novel_positive():
    closure = ast_shape.whitelist_shape_closure()
    assert len(closure) == 8
    v, l = Var("x"), Lit(0)
    mul = Op("mul", (v, l))
    affine = Op("add", (mul, l))
    cubic_inner = Op("add", (
        Op("add", (Op("mul", (l, _pow(v, 3))), Op("mul", (l, _pow(v, 2))))),
        Op("mul", (l, v))))
    members = (
        Op("add", (v, l)),                                   # counterexample_offset
        affine,                                              # affine_fit
        Op("add", (Op("mul", (l, _pow(v, 2))), l)),          # quadratic_fit
        Op("add", (Op("mul", (l, _pow(v, 5))), l)),          # quintic_fit（4 层嵌套 mul）
        Op("add", (mul, Op("mul", (v, l)))),                 # multivariable（无截距）
        If(Op("lt", (v, l)), affine, affine),                # piecewise
        Op("add", (cubic_inner, l)),                         # slope_anchored_cubic
        Op("add", (Op("mul", (l, _pow(v, 4))), l)),          # reduced_quartic
    )
    for m in members:
        assert ast_shape.closure_hash(m) in closure
    novel = Op("add", (Op("add", (v, v)), l))
    assert ast_shape.closure_hash(novel) not in closure


def test_ast_shape_no_numpy_import():
    src = (ROOT / "src" / "causal_rsi" / "modify" / "ast_shape.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(a.name.split(".")[0] != "numpy" for a in node.names)
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "numpy"


# ---------------------------------------------------------------- 解析契约

def _good_body():
    return _op("add", _op("mul", _var("r"), _lit(3)), _lit(1))


def test_parse_valid_response():
    text = json.dumps({"candidates": [{"target": "m", "body": _good_body()}]})
    parsed, rejected = llm_propose.parse_candidates(text)
    assert rejected == []
    assert len(parsed) == 1
    assert isinstance(parsed[0], CandidatePatch)
    assert parsed[0].target == "m"
    assert expr_to_dict(parsed[0].body) == _good_body()


@pytest.mark.parametrize("text", [
    "not json",
    "",
    json.dumps({"candidates": "x"}),
    json.dumps({"other": []}),
    json.dumps({"candidates": [{"target": "m", "body": "string body"}]}),
    json.dumps({"candidates": [{"target": "", "body": _good_body()}]}),
    json.dumps({"candidates": [{"target": 3, "body": _good_body()}]}),
    json.dumps({"candidates": [{"target": "m", "body": {"type": "op", "op": "pow",
              "args": [_var("r"), _lit(2)]}}]}),
    json.dumps({"candidates": [{"target": "m", "body": {"type": "op", "op": "add",
              "args": [_var("r")]}}]}),
    json.dumps({"candidates": [{"target": "m", "body": {"type": "unknown"}}]}),
    json.dumps({"candidates": [{"target": "m", "body": {"type": "lit", "value": [1]}}]}),
])
def test_parse_rejects_bad(text):
    parsed, rejected = llm_propose.parse_candidates(text)
    assert parsed == []
    assert len(rejected) == 1


def test_parse_does_not_check_node_count():
    """0866 §4：解析层只查语法；20 节点合法体过解析，节点预算留给四关。"""
    body = _var("r")
    for _ in range(19):
        body = _op("add", body, _lit(1))
    text = json.dumps({"candidates": [{"target": "m", "body": body}]})
    parsed, rejected = llm_propose.parse_candidates(text)
    assert len(parsed) == 1 and rejected == []


def test_llm_propose_no_network_imports():
    src = (ROOT / "src" / "causal_rsi" / "modify" / "llm_propose.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    banned = {"socket", "http", "urllib", "requests", "httpx", "aiohttp", "ftplib", "smtplib"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(a.name.split(".")[0] not in banned for a in node.names)
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] not in banned


def test_build_request_signature_no_score_or_family():
    import inspect
    params = list(inspect.signature(llm_propose.build_request).parameters)
    assert params == ["task_evidence", "syntax_spec", "examples"]


# ---------------------------------------------------------------- RAND 臂

def _load_rand():
    spec = importlib.util.spec_from_file_location(
        "a_0864_random_proposer", AUTO / "a_0864_random_proposer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rand_seed_reproducible_and_valid():
    rand = _load_rand()
    tid = "Q3-F1-T1"
    a = rand.sample_candidates(tid)
    b = rand.sample_candidates(tid)
    assert [expr_to_dict(c.body) for c in a] == [expr_to_dict(c.body) for c in b]
    assert len(a) == 3
    for c in a:
        assert c.target == "m"
        d = expr_to_dict(c.body)
        assert llm_propose.parse_candidates(json.dumps(
            {"candidates": [{"target": "m", "body": d}]}))[1] == []


def test_rand_different_tasks_differ():
    rand = _load_rand()
    a = rand.sample_candidates("Q3-F1-T1")
    b = rand.sample_candidates("Q3-F2-T1")
    assert [expr_to_dict(c.body) for c in a] != [expr_to_dict(c.body) for c in b]


# ---------------------------------------------------------------- LLM 存档包装

def test_propose_llm_reads_archive_offline(tmp_path):
    archive = tmp_path / "archive.jsonl"
    body = _good_body()
    row = {"task_id": "Q3-F1-T1", "arm": "LLM", "sample_idx": 0,
           "model": "test-model", "version": "test-v1", "temperature": 0.7,
           "seed": None, "request_sha256": "0" * 64, "request_text": "{}",
           "response_text": json.dumps({"candidates": [{"target": "m", "body": body}]}),
           "response_sha256": "1" * 64,
           "parsed": [{"target": "m", "body": body}], "parse_status": "ok"}
    archive.write_text(json.dumps(row) + "\n", encoding="utf-8")
    source = llm_propose.propose_llm("Q3-F1-T1", str(archive))
    tid, fid, true, wrong, hist, counter = next(all_tasks())
    gaps = detect(wrong, (hist, counter))
    cands = source(wrong, gaps, (hist, counter))
    assert len(cands) == 1
    assert expr_to_dict(cands[0].body) == body


def test_propose_llm_missing_task_raises(tmp_path):
    archive = tmp_path / "empty.jsonl"
    archive.write_text("", encoding="utf-8")
    source = llm_propose.propose_llm("Q3-F9-T9", str(archive))
    tid, fid, true, wrong, hist, counter = next(all_tasks())
    gaps = detect(wrong, (hist, counter))
    with pytest.raises(ValueError):
        source(wrong, gaps, (hist, counter))


# ---------------------------------------------------------------- 客户端离线契约

def _load_client():
    spec = importlib.util.spec_from_file_location(
        "llm_client_0864", ROOT / "scripts" / "llm_client_0864.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_client_key_absent_raises_offline(monkeypatch):
    monkeypatch.delenv("CAUSAL_RSI_LLM_KEY", raising=False)
    client = _load_client()
    with pytest.raises(RuntimeError):
        client.call_model("{}", {"provider": "x", "model": "x", "version": "x",
                                 "temperature": 0.7, "max_tokens": 100, "seed": None})


def test_client_archive_row_fields(tmp_path, monkeypatch):
    monkeypatch.delenv("CAUSAL_RSI_LLM_KEY", raising=False)
    client = _load_client()
    archive = tmp_path / "a.jsonl"
    with pytest.raises(RuntimeError):
        client.call_model("{}", {"provider": "x", "model": "x", "version": "x",
                                 "temperature": 0.7, "max_tokens": 100, "seed": None},
                          archive_path=str(archive), task_id="Q3-F1-T1", sample_idx=0)
    rows = [json.loads(line) for line in archive.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["parse_status"] == "call_failed"
    assert rows[0]["task_id"] == "Q3-F1-T1"
    assert rows[0]["sample_idx"] == 0
    assert "CAUSAL_RSI_LLM_KEY" not in archive.read_text(encoding="utf-8")