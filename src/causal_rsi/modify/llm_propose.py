"""0864/0866：LLM 候选解析与存档包装（无网络、无 apply，默认关闭）。

冻结依据 docs/0866 §4：
- body＝显式标签 JSON 对象（expr_from_dict 同构）；解析层只查语法合法性，
  不查节点数（节点/算子预算全部由四关 invariants 执行）。
- build_request(task_evidence, syntax_spec, examples) 签名不含 SCORE/族标签。
- propose_llm(task_id, archive_path) 返回 source(graph, gaps, evidence) 闭包，
  从存档 JSONL 读取已解析候选构造 CandidatePatch；不调模型、不读网络。
- 本模块禁止 import socket/http/urllib/requests 等网络库（契约测试静态检查）。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..ir.expr import If, Lit, Op, Var, _canonical_json, expr_from_dict, expr_to_dict
from .propose import CandidatePatch

MAX_CANDIDATES = 3


def _validate_body_dict(value: object) -> None:
    """递归语法校验（不查节点数）；非法即 raise，由 parse_candidates 计拒绝。"""
    if type(value) is not dict:
        raise ValueError("body 必须是显式标签 JSON 对象")
    tag = value.get("type")
    if tag == "lit":
        if set(value) != {"type", "value"}:
            raise ValueError("lit 字段不符")
        Lit(value["value"])  # 复用 M0 字面量白名单（拒 NaN/inf/容器）
        return
    if tag == "var":
        if set(value) != {"type", "name"}:
            raise ValueError("var 字段不符")
        Var(value["name"])
        return
    if tag == "op":
        if set(value) != {"type", "op", "args"}:
            raise ValueError("op 字段不符")
        args = value["args"]
        if type(args) is not list:
            raise ValueError("op.args 必须是 list")
        Op(value["op"], tuple(expr_from_dict(a) for a in args))
        for a in args:
            _validate_body_dict(a)
        return
    if tag == "if":
        if set(value) != {"type", "cond", "then", "otherwise"}:
            raise ValueError("if 字段不符")
        for key in ("cond", "then", "otherwise"):
            _validate_body_dict(value[key])
        If(expr_from_dict(value["cond"]), expr_from_dict(value["then"]),
           expr_from_dict(value["otherwise"]))
        return
    raise ValueError(f"未知或缺失 type 标签: {tag!r}")


def parse_candidates(response_text: str) -> tuple[list[CandidatePatch], list[dict]]:
    """解析模型返回；逐候选计 parse_rejected，不抛异常到驱动层。

    返回 (合法 CandidatePatch 列表, 拒绝记录列表)。解析层只查语法，不查节点数。
    """
    rejected: list[dict] = []
    try:
        payload = json.loads(response_text)
    except (ValueError, TypeError):
        rejected.append({"index": None, "reason": "non_json"})
        return [], rejected
    if type(payload) is not dict or type(payload.get("candidates")) is not list:
        rejected.append({"index": None, "reason": "missing_candidates_list"})
        return [], rejected
    parsed: list[CandidatePatch] = []
    for index, item in enumerate(payload["candidates"]):
        if len(parsed) >= MAX_CANDIDATES:
            rejected.append({"index": index, "reason": "over_candidate_cap"})
            continue
        try:
            if type(item) is not dict:
                raise ValueError("候选必须是 dict")
            target = item.get("target")
            if type(target) is not str or not target.strip():
                raise ValueError("target 必须是非空字符串")
            body = item.get("body")
            _validate_body_dict(body)
            expr = expr_from_dict(body)
            parsed.append(CandidatePatch(f"llm_{index}", target, expr))
        except (TypeError, ValueError, KeyError) as exc:
            rejected.append({"index": index, "reason": str(exc)})
    return parsed, rejected


def build_request(task_evidence: dict, syntax_spec: dict, examples: list) -> str:
    """构造发给模型的请求文本。签名不含 SCORE 真值/族标签/评价器状态（T3）。

    task_evidence 只含公开证据：observations/history/counterexample/graph_description。
    """
    payload = {
        "task_evidence": task_evidence,
        "syntax_spec": syntax_spec,
        "examples": examples,
    }
    return _canonical_json(payload)


def request_sha256(request_text: str) -> str:
    return hashlib.sha256(request_text.encode("utf-8")).hexdigest()


def propose_llm(task_id: str, archive_path: str):
    """返回 source(graph, gaps, evidence) 闭包：从存档读已解析候选，不调模型。"""
    path = Path(archive_path)

    def source(graph, gaps, evidence):
        rows = []
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("task_id") == task_id:
                    rows.append(row)
        if not rows:
            raise ValueError(f"存档无任务 {task_id!r} 的调用行")
        rows.sort(key=lambda r: r.get("sample_idx", 0))
        candidates: list[CandidatePatch] = []
        for row in rows:
            for index, item in enumerate(row.get("parsed", [])):
                if len(candidates) >= MAX_CANDIDATES:
                    break
                expr = expr_from_dict(item["body"])
                candidates.append(CandidatePatch(
                    f"llm_{row.get('sample_idx', 0)}_{index}", item["target"], expr))
        if not candidates:
            raise ValueError(f"存档任务 {task_id!r} 无合法解析候选")
        return tuple(candidates[:MAX_CANDIDATES])

    return source


__all__ = [
    "parse_candidates",
    "build_request",
    "request_sha256",
    "propose_llm",
    "MAX_CANDIDATES",
]