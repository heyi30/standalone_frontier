#!/usr/bin/env python3
"""Kimi prompt builder and direct chat client for the VLN workflow."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import requests
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from i2o2i_nav.llm.image_utils import make_image_message_part, redact_image_base64  # noqa: E402
from i2o2i_nav.llm.json_utils import extract_json  # noqa: E402


@dataclass
class KimiDecision:
    raw: str
    parsed: Dict[str, Any]
    messages: list[dict[str, Any]]


def load_yaml(path: Path) -> Dict[str, Any]:
    if path.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError(f"Kimi config must be a YAML file, got: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_config_value(value: Any) -> str:
    if value is None:
        return ""
    text = str(value)
    if text.startswith("${") and text.endswith("}"):
        return os.environ.get(text[2:-1], "")
    return text


def resolve_env_config_value(config: Dict[str, Any], value_key: str, env_key: str) -> str:
    value = config.get(value_key)
    if value is None:
        env_name = str(config.get(env_key, ""))
        if not env_name:
            return ""
        return os.environ.get(env_name, "")
    text = str(value)
    if text.startswith("${") and text.endswith("}"):
        return os.environ.get(text[2:-1], "")
    return text


def build_kimi_messages(
    prompt_config: Dict[str, Any],
    skill_doc: str,
    context: Dict[str, Any],
    first_frame: Any,
    current_frame: Any,
) -> list[dict[str, Any]]:
    """Build the multimodal Kimi messages for one workflow decision."""
    system_prompt = str(prompt_config.get("system_prompt", "")).strip()
    system_prompt = f"{system_prompt}\n\n{skill_doc}".strip()
    image_max_size = int(prompt_config.get("image_max_size", 640))
    content = [
        {
            "type": "text",
            "text": (
                "Current decision context follows. Return only JSON.\n"
                + json.dumps(context, ensure_ascii=False, indent=2)
            ),
        },
        {"type": "text", "text": "First front-camera image:"},
        make_image_message_part(first_frame, max_size=image_max_size, detail="auto"),
        {"type": "text", "text": "Current front-camera image:"},
        make_image_message_part(current_frame, max_size=image_max_size, detail="auto"),
    ]
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]


def _print_messages(messages: list[dict[str, Any]]) -> None:
    """Print user-facing text parts of the messages, with image parts marked.

    The system prompt (which includes the skill documentation and response rules)
    is intentionally omitted from the log to keep the printed input concise.
    """
    print("[kimi] prompt text begin", flush=True)
    for idx, msg in enumerate(messages):
        role = msg.get("role", "unknown")
        if role == "system":
            continue
        print(f"\n--- message {idx} | role={role} ---", flush=True)
        content = msg.get("content", "")
        if isinstance(content, list):
            for part_idx, part in enumerate(content):
                part_type = part.get("type", "unknown")
                if part_type == "text":
                    print(part.get("text", ""), flush=True)
                elif part_type == "image_url":
                    print("<image_url>", flush=True)
                else:
                    print(f"<{part_type}>", flush=True)
        else:
            print(content, flush=True)
    print("\n[kimi] prompt text end", flush=True)


class DirectOpenAICompatibleChat:
    """Minimal OpenAI-compatible chat caller for Kimi-compatible endpoints."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.api_key = resolve_env_config_value(config, "api_key", "api_key_env")
        self.base_url = resolve_env_config_value(config, "base_url", "base_url_env").rstrip("/")
        self.model = resolve_env_config_value(config, "model", "model_env")
        self.timeout = float(config.get("timeout", config.get("timeout_sec", config.get("timeout_s", 60.0))))

    def is_available(self) -> bool:
        return bool(self.api_key and self.model and self.base_url)

    def chat(self, messages: list[dict[str, Any]], temperature: Optional[float], json_mode: bool) -> str:
        if not self.is_available():
            raise RuntimeError("Kimi direct HTTP client is unavailable. Set api key, base_url, and model.")

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if json_mode and bool(self.config.get("use_response_format", False)):
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}/chat/completions"
        max_retries = int(self.config.get("max_retries", 2))
        retry_delay = float(self.config.get("retry_delay_sec", 2.0))
        last_exc: Optional[Exception] = None

        for attempt in range(max_retries + 1):
            try:
                resp = requests.post(url, headers=headers, data=json.dumps(payload), timeout=self.timeout)
                if resp.status_code >= 400:
                    raise RuntimeError(
                        f"Kimi API error {resp.status_code} for model {self.model} at {url}: {resp.text[:1000]}"
                    )
                data = resp.json()
                try:
                    return str(data["choices"][0]["message"]["content"]).strip()
                except (KeyError, IndexError, TypeError) as parse_exc:
                    raise RuntimeError(f"Unexpected Kimi response: {data}") from parse_exc
            except Exception as exc:
                last_exc = exc
                if attempt < max_retries and self._is_retryable(exc):
                    wait = retry_delay * (2 ** attempt)
                    print(f"[kimi] retryable chat error, retry in {wait:.1f}s: {exc}", flush=True)
                    time.sleep(wait)
                    continue
                raise
        raise last_exc or RuntimeError("Kimi direct HTTP chat failed")

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        text = str(exc).lower()
        return "429" in text or "timeout" in text or "temporarily" in text or "503" in text


class KimiVlnDecisionClient:
    """Build prompts, call Kimi, and parse one VLN decision."""

    def __init__(self, kimi_config: Dict[str, Any], prompt_config: Dict[str, Any], skill_doc: str):
        self.kimi_config = kimi_config
        self.prompt_config = prompt_config
        self.skill_doc = skill_doc
        self.chat_client = DirectOpenAICompatibleChat(kimi_config)

    def is_available(self) -> bool:
        return self.chat_client.is_available()

    def build_messages(self, context: Dict[str, Any], first_frame: Any, current_frame: Any) -> list[dict[str, Any]]:
        return build_kimi_messages(
            self.prompt_config,
            self.skill_doc,
            context,
            first_frame,
            current_frame,
        )

    def decide(self, context: Dict[str, Any], first_frame: Any, current_frame: Any) -> KimiDecision:
        messages = self.build_messages(context, first_frame, current_frame)
        _print_messages(messages)
        raw = self.chat_client.chat(
            messages,
            temperature=self._temperature(),
            json_mode=True,
        )
        parsed = extract_json(raw)
        if not isinstance(parsed, dict):
            raise ValueError(f"Kimi output must be a JSON object, got {type(parsed).__name__}")
        return KimiDecision(raw=raw, parsed=parsed, messages=messages)

    def _temperature(self) -> Optional[float]:
        raw = self.prompt_config.get("temperature", self.kimi_config.get("temperature", None))
        if raw is None:
            return None
        return float(raw)


def default_test_context() -> Dict[str, Any]:
    return {
        "step": 0,
        "active_vln_running": False,
        "active_vln_name": "none",
        "pose": {"x": 10.0, "y": 2.0, "z": 0.6, "yaw": 0.0, "yaw_deg": 0.0},
        "distances": {"uninavid_exit_target_m": 9.2, "socialnav_goal_m": 38.0},
        "task": {
            "uninavid_instruction": "Find the openoutdoor exit and go outside.",
            "socialnav_instruction": "Follow the outdoor route to the destination.",
            "socialnav_goal_xyz": [-24.11, -12.88, 0.55],
            "socialnav_route_path": "amap_route_001.json",
        },
        "memory": "",
    }


def load_image_or_blank(path: str, width: int = 640, height: int = 480) -> Any:
    if path:
        return Path(path)
    return np.zeros((height, width, 3), dtype=np.uint8)


def ping_kimi(client: DirectOpenAICompatibleChat) -> str:
    return client.chat(
        [
            {
                "role": "user",
                "content": 'Reply only "pong" to confirm the API is working.',
            }
        ],
        temperature=None,
        json_mode=False,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unit-test Kimi VLN prompt construction and chat")
    parser.add_argument("--kimi-config", default=str(PROJECT_ROOT / "configs/agent/kimi.yaml"), help="YAML Kimi config")
    parser.add_argument("--prompt-config", default=str(PROJECT_ROOT / "configs/prompts/kimi_vln_workflow.yaml"))
    parser.add_argument("--skill-doc", default=str(PROJECT_ROOT / "scripts/run/workflows/python/skill.md"))
    parser.add_argument("--context-json", default="", help="Optional JSON file overriding the default test context")
    parser.add_argument("--first-image", default="", help="Optional first-frame image path")
    parser.add_argument("--current-image", default="", help="Optional current-frame image path")
    parser.add_argument("--dry-run", action="store_true", help="Build and print redacted messages without calling Kimi")
    parser.add_argument("--print-config", action="store_true", help="Print resolved Kimi config without exposing the key")
    parser.add_argument("--test-api", action="store_true", help="Send a tiny text-only API check and print the raw response")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    kimi_config = load_yaml(Path(args.kimi_config))
    prompt_config = load_yaml(Path(args.prompt_config))
    skill_doc = Path(args.skill_doc).read_text(encoding="utf-8")
    if args.context_json:
        context = json.loads(Path(args.context_json).read_text(encoding="utf-8"))
    else:
        context = default_test_context()

    first_frame = load_image_or_blank(args.first_image)
    current_frame = load_image_or_blank(args.current_image)
    client = KimiVlnDecisionClient(kimi_config, prompt_config, skill_doc)
    messages = client.build_messages(context, first_frame, current_frame)

    if args.print_config:
        chat = client.chat_client
        print(
            json.dumps(
                {
                    "config_path": str(Path(args.kimi_config)),
                    "base_url": chat.base_url,
                    "model": chat.model,
                    "timeout": chat.timeout,
                    "api_key_present": bool(chat.api_key),
                    "api_key_len": len(chat.api_key or ""),
                    "api_key_prefix": (chat.api_key or "")[:8],
                    "temperature": client._temperature(),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.test_api:
        print(ping_kimi(client.chat_client))
        return 0

    if args.dry_run:
        print(redact_image_base64(json.dumps(messages, ensure_ascii=False, indent=2)))
        return 0

    decision = client.decide(context, first_frame, current_frame)
    print("[kimi-test] raw output begin")
    print(decision.raw)
    print("[kimi-test] raw output end")
    print(json.dumps(decision.parsed, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
