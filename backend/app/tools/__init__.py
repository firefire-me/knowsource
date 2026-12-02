"""Tool protocol and gateway for KnowSource demo agents."""

from .gateway import ToolGateway
from .protocol import ToolError, ToolResult, ToolSpec

__all__ = ["ToolError", "ToolGateway", "ToolResult", "ToolSpec"]
