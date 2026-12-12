"""让仓库约定的直接 pytest 命令能导入 src 布局。"""
from pathlib import Path
import sys


SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
