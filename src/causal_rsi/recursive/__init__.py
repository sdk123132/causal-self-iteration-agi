"""只读递归接口及默认不自动启用的受限 proposer 执行接口。"""

from .interface import (
    install_executable_propose_interface,
    install_quadratic_propose_interface,
    install_readonly_recursive_interface,
)

__all__ = [
    "install_executable_propose_interface",
    "install_quadratic_propose_interface",
    "install_readonly_recursive_interface",
]
