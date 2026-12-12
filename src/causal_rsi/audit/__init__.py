"""M0-4 审计接口：事件日志哈希链与 replay。"""

from .eventlog import EventLog, LoggedEvent

__all__ = ["EventLog", "LoggedEvent"]
