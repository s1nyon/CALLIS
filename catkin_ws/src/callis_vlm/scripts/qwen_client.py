"""Minimal OpenAI-compatible client for Qwen chat completions.

This module only depends on the Python standard library.  It is intentionally
small and self-contained so it can be imported by ROS nodes without pulling in
third-party HTTP clients.
"""

import base64
import json
import os
import re
import socket
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence


_DEFAULT_API_KEY_ENV = "DASHSCOPE_API_KEY"
_DEFAULT_MAX_TOKENS = 220
_DEFAULT_TIMEOUT_S = 8.0
_DEFAULT_TEMPERATURE = 0.2


def _strip_env_value(value: str) -> str:
    """Return a dotenv value with quoting and unquoted comments removed."""
    value = value.strip()
    if not value:
        return ""

    quote = value[0]
    if quote in ("'", '"'):
        chars = []
        index = 1
        while index < len(value):
            char = value[index]
            if quote == '"' and char == "\\" and index + 1 < len(value):
                next_char = value[index + 1]
                if next_char in ('"', "\\"):
                    chars.append(next_char)
                    index += 2
                    continue
            if char == quote:
                return "".join(chars)
            chars.append(char)
            index += 1
        # A malformed, unterminated quote: use whatever was after the quote.
        return "".join(chars).strip()

    comment_index = value.find("#")
    if comment_index >= 0:
        value = value[:comment_index]
    return value.strip()


def _value_from_env_file(env_path: str, key: str) -> Optional[str]:
    expanded_path = os.path.expanduser(os.fspath(env_path))
    try:
        with open(expanded_path, "r", encoding="utf-8") as handle:
            lines = handle.readlines()
    except OSError:
        raise ValueError("无法读取指定的 env 文件: {0}".format(expanded_path)) from None

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        match = re.match(r"^export\s+(.*)$", line)
        if match:
            line = match.group(1).strip()

        if "=" not in line:
            continue

        name, value = line.split("=", 1)
        if name.strip() != key:
            continue

        parsed = _strip_env_value(value)
        if parsed:
            return parsed

    return None


def load_api_key(
    env_file: Optional[str] = None,
    api_key_env: str = _DEFAULT_API_KEY_ENV,
) -> str:
    """Load an API key from the environment, then from a dotenv-style file.

    The returned value is never echoed in an exception.  ``env_file`` supports
    ``~`` expansion, comments, ``export`` prefixes, and single/double quoted
    values.
    """
    env_value = os.environ.get(api_key_env)
    if env_value is not None and env_value.strip():
        return env_value.strip()

    if env_file:
        file_value = _value_from_env_file(env_file, api_key_env)
        if file_value:
            return file_value.strip()

    raise ValueError(
        "未找到 API 密钥：请设置环境变量 {0}，或在 env 文件中配置该项".format(
            api_key_env
        )
    )


@dataclass
class QwenClientConfig:
    base_url: str
    model: str
    api_key: str = field(repr=False)
    timeout_s: float = _DEFAULT_TIMEOUT_S
    max_tokens: int = _DEFAULT_MAX_TOKENS
    temperature: float = _DEFAULT_TEMPERATURE
    enable_thinking: bool = False
    bypass_proxy: bool = True


def _coerce_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("1", "true", "yes", "on"):
            return True
        if lowered in ("0", "false", "no", "off"):
            return False
    if isinstance(value, (int, float)):
        return bool(value)
    return default


def load_client_config(
    config_path: str,
    model_override: Optional[str] = None,
    env_file_override: Optional[str] = None,
    timeout_override: Optional[float] = None,
) -> QwenClientConfig:
    """Read a JSON config file and fill in the API key from the environment."""
    expanded_path = os.path.expanduser(os.fspath(config_path))
    try:
        with open(expanded_path, "r", encoding="utf-8") as handle:
            config = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "配置文件不是合法 JSON: {0} (line {1})".format(
                expanded_path, exc.lineno
            )
        ) from None
    except OSError:
        raise ValueError("无法读取配置文件: {0}".format(expanded_path)) from None

    if not isinstance(config, dict):
        raise ValueError("配置文件根节点必须是 JSON 对象")

    base_url = config.get("base_url")
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("配置缺少有效的 base_url")

    if model_override is not None:
        model = str(model_override).strip()
    else:
        model_value = config.get("model")
        model = model_value.strip() if isinstance(model_value, str) else ""
    if not model:
        raise ValueError("配置缺少有效的 model")

    api_key_env_value = config.get("api_key_env", _DEFAULT_API_KEY_ENV)
    api_key_env = (
        api_key_env_value.strip()
        if isinstance(api_key_env_value, str) and api_key_env_value.strip()
        else _DEFAULT_API_KEY_ENV
    )

    if env_file_override is not None:
        env_file = env_file_override
    else:
        env_file = config.get("env_file")
    if env_file is not None and not isinstance(env_file, (str, os.PathLike)):
        raise ValueError("配置中的 env_file 必须是路径字符串")

    try:
        if timeout_override is not None:
            timeout_s = float(timeout_override)
        else:
            timeout_s = float(config.get("timeout_s", _DEFAULT_TIMEOUT_S))
    except (TypeError, ValueError):
        raise ValueError("配置中的 timeout_s 必须是数字") from None

    try:
        max_tokens = int(config.get("max_tokens", _DEFAULT_MAX_TOKENS))
    except (TypeError, ValueError):
        raise ValueError("配置中的 max_tokens 必须是整数") from None

    try:
        temperature = float(config.get("temperature", _DEFAULT_TEMPERATURE))
    except (TypeError, ValueError):
        raise ValueError("配置中的 temperature 必须是数字") from None

    enable_thinking = _coerce_bool(config.get("enable_thinking", False), False)
    bypass_proxy = _coerce_bool(config.get("bypass_proxy", True), True)

    api_key = load_api_key(env_file=env_file, api_key_env=api_key_env)

    return QwenClientConfig(
        base_url=base_url.strip(),
        model=model,
        api_key=api_key,
        timeout_s=timeout_s,
        max_tokens=max_tokens,
        temperature=temperature,
        enable_thinking=enable_thinking,
        bypass_proxy=bypass_proxy,
    )


@dataclass
class QwenCallResult:
    ok: bool
    mode: str
    model: str
    latency_s: float
    parsed: Optional[Dict[str, Any]]
    raw_text: str
    usage: Dict[str, Any]
    error: Optional[str] = None
    http_status: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _strip_markdown_fence(text: str) -> str:
    stripped = text.strip()
    start = re.match(
        r"^```[ \t]*(?:json)?[ \t]*\r?\n?", stripped, flags=re.IGNORECASE
    )
    if start:
        stripped = stripped[start.end():]
    end = re.search(r"\r?\n?[ \t]*```[ \t]*$", stripped)
    if end:
        stripped = stripped[: end.start()]
    return stripped.strip()


def extract_json_object(text: str) -> Dict[str, Any]:
    """Extract the first/outermost JSON object from model text.

    Markdown code fences and short prose around the object are tolerated.  The
    function always returns a ``dict`` or raises ``ValueError``.
    """
    if not isinstance(text, str):
        raise ValueError("模型输出不是文本")

    cleaned = _strip_markdown_fence(text.lstrip("\ufeff"))
    if not cleaned:
        raise ValueError("模型输出为空，未找到 JSON 对象")

    try:
        value = json.loads(cleaned)
    except (json.JSONDecodeError, ValueError):
        value = None
    else:
        if isinstance(value, dict):
            return value
        raise ValueError("JSON 根节点必须是对象")

    decoder = json.JSONDecoder()
    for index, char in enumerate(cleaned):
        if char != "{":
            continue
        try:
            candidate, _ = decoder.raw_decode(cleaned[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict):
            return candidate

    raise ValueError("未找到可解析的 JSON 对象")


class QwenClient:
    """Small OpenAI-compatible chat client with total error containment."""

    def __init__(self, config: QwenClientConfig, opener: Any = None):
        self.config = config
        self._opener = opener
        if opener is None and config.bypass_proxy:
            # Build an opener with an empty ProxyHandler so a stale local proxy
            # in the environment cannot silently break the request.
            self._opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({})
            )

    def _chat_url(self) -> str:
        base_url = (self.config.base_url or "").strip()
        if not base_url:
            raise ValueError("base_url 为空")
        if base_url.rstrip("/").lower().endswith("/chat/completions"):
            return base_url.rstrip("/")
        return base_url.rstrip("/") + "/chat/completions"

    def _redact(self, message: Any) -> str:
        text = str(message)
        key = self.config.api_key
        if key:
            text = text.replace(key, "[REDACTED]")
        return text[:1200]

    @staticmethod
    def _response_status(response: Any) -> Optional[int]:
        status = getattr(response, "status", None)
        if status is None:
            try:
                status = response.getcode()
            except Exception:
                status = None
        try:
            return int(status) if status is not None else None
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _content_text(body: Dict[str, Any]) -> str:
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("响应缺少 choices")
        first = choices[0]
        if not isinstance(first, dict):
            raise ValueError("响应 choices 格式错误")
        message = first.get("message")
        if not isinstance(message, dict):
            raise ValueError("响应缺少 message")
        content = message.get("content")

        if isinstance(content, str):
            return content
        if content is None:
            raise ValueError("响应中的 message.content 为空")
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            if parts:
                return "\n".join(parts)
            raise ValueError("响应中的 message.content 没有文本")
        return json.dumps(content, ensure_ascii=False)

    def _make_result(
        self,
        *,
        ok: bool,
        mode: str,
        started_at: float,
        parsed: Optional[Dict[str, Any]] = None,
        raw_text: str = "",
        usage: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
        http_status: Optional[int] = None,
    ) -> QwenCallResult:
        return QwenCallResult(
            ok=ok,
            mode=mode,
            model=self.config.model,
            latency_s=round(max(0.0, time.monotonic() - started_at), 6),
            parsed=parsed,
            raw_text=raw_text,
            usage=usage if isinstance(usage, dict) else {},
            error=self._redact(error) if error is not None else None,
            http_status=http_status,
        )

    def chat_json(
        self,
        system_prompt: str,
        user_text: str,
        image_png_bytes: Optional[bytes] = None,
        extra_images_png: Optional[Sequence[bytes]] = None,
    ) -> QwenCallResult:
        """Call chat/completions and parse the assistant content as JSON.

        Supports zero, one (``image_png_bytes``), or multiple PNG images
        (``image_png_bytes`` followed by ``extra_images_png``) in a single VLM turn.
        No exception escapes this method: transport, HTTP, and parsing failures
        are all represented by ``QwenCallResult(ok=False, ...)``.
        """
        started_at = time.monotonic()
        images: List[bytes] = []
        if image_png_bytes is not None:
            images.append(bytes(image_png_bytes))
        if extra_images_png:
            for img in extra_images_png:
                if img is not None:
                    images.append(bytes(img))
        mode = "vlm" if images else "llm"
        raw_text = ""
        usage: Dict[str, Any] = {}
        http_status: Optional[int] = None

        try:
            if images:
                user_content: Any = [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,{0}".format(
                                base64.b64encode(img_bytes).decode("ascii")
                            )
                        },
                    }
                    for img_bytes in images
                ]
                user_content.append({"type": "text", "text": str(user_text)})
            else:
                user_content = str(user_text)

            request_body = {
                "model": self.config.model,
                "messages": [
                    {"role": "system", "content": str(system_prompt)},
                    {"role": "user", "content": user_content},
                ],
                "max_tokens": self.config.max_tokens,
                "temperature": self.config.temperature,
                "enable_thinking": self.config.enable_thinking,
                "response_format": {"type": "json_object"},
            }
            data = json.dumps(request_body, ensure_ascii=False).encode("utf-8")
            request = urllib.request.Request(
                self._chat_url(),
                data=data,
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "Authorization": "Bearer {0}".format(self.config.api_key),
                },
                method="POST",
            )

            timeout_s = float(self.config.timeout_s)
            if self._opener is not None:
                response = self._opener.open(request, timeout=timeout_s)
            else:
                response = urllib.request.urlopen(request, timeout=timeout_s)

            try:
                response_bytes = response.read()
                http_status = self._response_status(response)
            finally:
                close = getattr(response, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass

            if isinstance(response_bytes, bytes):
                raw_text = response_bytes.decode("utf-8", errors="replace")
            else:
                raw_text = str(response_bytes)

            try:
                body = json.loads(raw_text)
            except json.JSONDecodeError as exc:
                return self._make_result(
                    ok=False,
                    mode=mode,
                    started_at=started_at,
                    raw_text=raw_text,
                    usage=usage,
                    error="响应不是合法 JSON: {0}".format(exc),
                    http_status=http_status,
                )

            if not isinstance(body, dict):
                return self._make_result(
                    ok=False,
                    mode=mode,
                    started_at=started_at,
                    raw_text=raw_text,
                    usage=usage,
                    error="响应 JSON 根节点不是对象",
                    http_status=http_status,
                )

            usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}

            if body.get("error") is not None:
                return self._make_result(
                    ok=False,
                    mode=mode,
                    started_at=started_at,
                    raw_text=raw_text,
                    usage=usage,
                    error="API 返回错误: {0}".format(body.get("error")),
                    http_status=http_status,
                )

            content_text = self._content_text(body)
            parsed = extract_json_object(content_text)
            return self._make_result(
                ok=True,
                mode=mode,
                started_at=started_at,
                parsed=parsed,
                raw_text=raw_text,
                usage=usage,
                http_status=http_status,
            )

        except urllib.error.HTTPError as exc:
            http_status = exc.code
            error_body = ""
            try:
                error_body = exc.read().decode("utf-8", errors="replace").strip()
            except Exception:
                error_body = ""
            if not error_body:
                error_body = str(exc.reason or exc)
            return self._make_result(
                ok=False,
                mode=mode,
                started_at=started_at,
                raw_text=raw_text,
                usage=usage,
                error="HTTP {0}: {1}".format(exc.code, error_body[:800]),
                http_status=http_status,
            )
        except (socket.timeout, TimeoutError) as exc:
            return self._make_result(
                ok=False,
                mode=mode,
                started_at=started_at,
                raw_text=raw_text,
                usage=usage,
                error="请求超时（{0}s）: {1}".format(self.config.timeout_s, exc),
                http_status=http_status,
            )
        except urllib.error.URLError as exc:
            return self._make_result(
                ok=False,
                mode=mode,
                started_at=started_at,
                raw_text=raw_text,
                usage=usage,
                error="网络请求失败: {0}".format(exc.reason),
                http_status=http_status,
            )
        except json.JSONDecodeError as exc:
            return self._make_result(
                ok=False,
                mode=mode,
                started_at=started_at,
                raw_text=raw_text,
                usage=usage,
                error="JSON 解析失败: {0}".format(exc),
                http_status=http_status,
            )
        except ValueError as exc:
            return self._make_result(
                ok=False,
                mode=mode,
                started_at=started_at,
                raw_text=raw_text,
                usage=usage,
                error="响应内容无效: {0}".format(exc),
                http_status=http_status,
            )
        except Exception as exc:  # Defensive containment for custom openers.
            return self._make_result(
                ok=False,
                mode=mode,
                started_at=started_at,
                raw_text=raw_text,
                usage=usage,
                error="请求失败: {0}".format(exc),
                http_status=http_status,
            )