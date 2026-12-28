"""Entry point: `python server/npu_rag_mcp/__main__.py` or `python -m npu_rag_mcp`."""

from __future__ import annotations

import os
import sys

if __package__ in (None, ""):
    _pkg_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _pkg_parent not in sys.path:
        sys.path.insert(0, _pkg_parent)

from npu_rag_mcp.mcp import main

if __name__ == "__main__":
    main()
