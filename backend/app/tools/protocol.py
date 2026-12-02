"""Shared tool protocol models.

The runtime owns budgeting, approvals, and durable ledgers.  These models keep
the tool package independent from runtime storage so API integration can adapt
plain dictionaries without an import cycle.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ToolStatus = Literal["succeeded", "failed", "blocked"]
EffectType = Literal["read_only", "draft_write", "requires_approval"]


class ToolError(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    message: str
    retryable: bool = False
    details: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: ToolStatus
    output: dict[str, Any] = Field(default_factory=dict)
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    artifact_ids: list[str] = Field(default_factory=list)
    error: ToolError | None = None

    @classmethod
    def succeeded(
        cls,
        output: dict[str, Any] | None = None,
        *,
        evidence: list[dict[str, Any]] | None = None,
        artifact_ids: list[str] | None = None,
    ) -> "ToolResult":
        return cls(
            status="succeeded",
            output=output or {},
            evidence=evidence or [],
            artifact_ids=artifact_ids or [],
        )

    @classmethod
    def failed(
        cls,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        details: dict[str, Any] | None = None,
        output: dict[str, Any] | None = None,
    ) -> "ToolResult":
        return cls(
            status="failed",
            output=output or {},
            error=ToolError(
                code=code,
                message=message,
                retryable=retryable,
                details=details or {},
            ),
        )

    @classmethod
    def blocked(
        cls,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        details: dict[str, Any] | None = None,
        output: dict[str, Any] | None = None,
    ) -> "ToolResult":
        return cls(
            status="blocked",
            output=output or {},
            error=ToolError(
                code=code,
                message=message,
                retryable=retryable,
                details=details or {},
            ),
        )


class ToolSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    capability: str
    effect_type: EffectType
    timeout: float
