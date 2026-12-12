"""0864/0866：唯一允许出网的模块。密钥只从 CAUSAL_RSI_LLM_KEY 读取，不落盘不打印。

冻结依据 docs/0866 §4 / 0864 §4.3、§5：
- call_model(request_text, model_config) -> response_text；model_config 从附录 B 冻结表读取。
- 每次调用写存档行（0864 §5.1 字段全集）；网络失败/超时记 parse_status="call_failed"，不重试。
- 无凭据时 raise RuntimeError（科学执行 BLOCKED）；不猜模型、不降级离线模拟。
- 本模块是仓库唯一网络出口；src/causal_rsi/modify/llm_propose.py 不含网络代码。
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

KEY_ENV = "CAUSAL_RSI_LLM_KEY"
ARCHIVE_FIELDS = (
    "task_id", "arm", "sample_idx", "model", "version", "temperature", "seed",
    "request_sha256", "request_text", "response_text", "response_sha256",
    "parsed", "parse_status",
)


class LLMClientError(RuntimeError):
    pass


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_archive_row(archive_path, row: dict) -> None:
    if archive_path is None:
        return
    ordered = {key: row.get(key) for key in ARCHIVE_FIELDS}
    path = Path(archive_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(ordered, ensure_ascii=True, sort_keys=True) + "\n")


def call_model(request_text: str, model_config: dict, *, archive_path=None,
               task_id: str = "", sample_idx: int = 0, arm: str = "LLM",
               parsed=None) -> str:
    """执行一次模型调用并写存档行。无凭据/失败均记 call_failed，不重试。

    parsed：调用方解析后的候选列表 [{"target","body"}]，写入存档行供 propose_llm
    确定性重建（0866 §4）。客户端只记录不使用，解析在 llm_propose.parse_candidates。
    """
    request_hash = _sha(request_text)
    base_row = {
        "task_id": task_id, "arm": arm, "sample_idx": sample_idx,
        "model": model_config.get("model"), "version": model_config.get("version"),
        "temperature": model_config.get("temperature"), "seed": model_config.get("seed"),
        "request_sha256": request_hash, "request_text": request_text,
        "response_text": "", "response_sha256": _sha(""),
        "parsed": [] if parsed is None else list(parsed), "parse_status": "call_failed",
    }
    key = os.environ.get(KEY_ENV)
    if not key:
        _write_archive_row(archive_path, base_row)
        raise LLMClientError("CAUSAL_RSI_LLM_KEY 不存在；科学执行 BLOCKED，不出网")
    # 凭据存在时的真实出网路径在附录 B 模型冻结表就绪后启用；当前不猜提供方/端点。
    provider = model_config.get("provider")
    if not provider or not model_config.get("model"):
        _write_archive_row(archive_path, base_row)
        raise LLMClientError("模型冻结表未就绪（provider/model 缺失）；不出网")
    try:
        response_text = _transport(request_text, model_config, key)
    except Exception as exc:  # 网络失败/超时：记 call_failed，不重试（保 36 硬计数）
        base_row["parse_status"] = "call_failed"
        _write_archive_row(archive_path, base_row)
        raise LLMClientError(f"模型调用失败（不重试）: {type(exc).__name__}") from exc
    base_row["response_text"] = response_text
    base_row["response_sha256"] = _sha(response_text)
    base_row["parse_status"] = "ok"
    _write_archive_row(archive_path, base_row)
    return response_text


def _transport(request_text: str, model_config: dict, key: str) -> str:
    """真实出网传输。附录 B 冻结表就绪前不实现具体端点，避免猜测提供方。"""
    raise LLMClientError("传输层未冻结：附录 B 模型冻结表就绪前禁止出网")


__all__ = ["call_model", "LLMClientError", "KEY_ENV", "ARCHIVE_FIELDS"]