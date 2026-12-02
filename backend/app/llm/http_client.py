"""极简 OpenAI 兼容 HTTP 客户端（标准库 urllib 实现，零第三方依赖）。

硅基流动与 DeepSeek 都暴露 OpenAI 兼容 REST 接口，请求形态一致，
统一用 urllib 实现，避免为少量请求引入 openai/httpx 重依赖。
任何网络/解析异常统一封装为 LLMHTTPError，交由上层做离线回退。
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any


class LLMHTTPError(Exception):
    """在线模型调用失败（网络、超时、非 2xx、返回体异常）。"""


def post_json(
    url: str,
    api_key: str,
    payload: dict[str, Any],
    timeout: float,
) -> dict[str, Any]:
    """发起 OpenAI 兼容 POST 请求并返回解析后的 JSON。

    注意：api_key 只进请求头，绝不写进异常信息或日志。
    """
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        # 不回显响应体，防止厂商把请求信息（含敏感内容）带进错误
        raise LLMHTTPError(f"HTTP {exc.code} 调用失败: {url}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LLMHTTPError(f"网络不可达或超时: {url}") from exc

    try:
        return json.loads(body)
    except json.JSONDecodeError as exc:
        raise LLMHTTPError("返回体不是合法 JSON") from exc
