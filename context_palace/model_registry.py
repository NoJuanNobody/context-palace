"""
Dynamic Model Context Window Registry and Local Agent Session Detector.
Automatically resolves LLM context window capacities (from 32K local MLX/Ollama
models up to 1M/2M Gemini/Claude/GPT-4.1 models) and inspects live agent transcripts.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from context_palace.models import AgentSession, ModelWindowSpec, estimate_tokens


BUILTIN_MODEL_SPECS: Dict[str, ModelWindowSpec] = {
    # Google Gemini family
    "gemini-2.5-pro": ModelWindowSpec(
        model_id="gemini-2.5-pro",
        canonical_name="Gemini 2.5 Pro",
        provider="google",
        max_context_tokens=2_000_000,
        max_output_tokens=65_536,
    ),
    "gemini-1.5-pro": ModelWindowSpec(
        model_id="gemini-1.5-pro",
        canonical_name="Gemini 1.5 Pro",
        provider="google",
        max_context_tokens=2_000_000,
        max_output_tokens=8_192,
    ),
    "gemini-2.5-flash": ModelWindowSpec(
        model_id="gemini-2.5-flash",
        canonical_name="Gemini 2.5 Flash",
        provider="google",
        max_context_tokens=1_000_000,
        max_output_tokens=65_536,
    ),
    "gemini-2.0-flash": ModelWindowSpec(
        model_id="gemini-2.0-flash",
        canonical_name="Gemini 2.0 Flash",
        provider="google",
        max_context_tokens=1_000_000,
        max_output_tokens=8_192,
    ),
    "gemini-4-argon": ModelWindowSpec(
        model_id="gemini-4-argon",
        canonical_name="Gemini 4 Argon",
        provider="google",
        max_context_tokens=1_000_000,
        max_output_tokens=65_536,
    ),
    "gemini-3.1-pro": ModelWindowSpec(
        model_id="gemini-3.1-pro",
        canonical_name="Gemini 3.1 Pro",
        provider="google",
        max_context_tokens=2_000_000,
        max_output_tokens=65_536,
    ),
    # Anthropic Claude family
    "claude-sonnet-4-5-1m": ModelWindowSpec(
        model_id="claude-sonnet-4-5-1m",
        canonical_name="Claude Sonnet 4.5 (1M)",
        provider="anthropic",
        max_context_tokens=1_000_000,
        max_output_tokens=64_000,
    ),
    "claude-opus-4-6-1m": ModelWindowSpec(
        model_id="claude-opus-4-6-1m",
        canonical_name="Claude Opus 4.6 (1M)",
        provider="anthropic",
        max_context_tokens=1_000_000,
        max_output_tokens=64_000,
    ),
    "claude-opus-5-5": ModelWindowSpec(
        model_id="claude-opus-5-5",
        canonical_name="Claude Opus 5.5",
        provider="anthropic",
        max_context_tokens=200_000,
        max_output_tokens=64_000,
    ),
    "claude-opus-4-6": ModelWindowSpec(
        model_id="claude-opus-4-6",
        canonical_name="Claude Opus 4.6",
        provider="anthropic",
        max_context_tokens=200_000,
        max_output_tokens=64_000,
    ),
    "claude-sonnet-4-5": ModelWindowSpec(
        model_id="claude-sonnet-4-5",
        canonical_name="Claude Sonnet 4.5",
        provider="anthropic",
        max_context_tokens=200_000,
        max_output_tokens=64_000,
    ),
    "claude-opus-4": ModelWindowSpec(
        model_id="claude-opus-4",
        canonical_name="Claude Opus 4",
        provider="anthropic",
        max_context_tokens=200_000,
        max_output_tokens=32_000,
    ),
    "claude-3-7-sonnet": ModelWindowSpec(
        model_id="claude-3-7-sonnet",
        canonical_name="Claude 3.7 Sonnet",
        provider="anthropic",
        max_context_tokens=200_000,
        max_output_tokens=64_000,
    ),
    "claude-3-5-sonnet": ModelWindowSpec(
        model_id="claude-3-5-sonnet",
        canonical_name="Claude 3.5 Sonnet",
        provider="anthropic",
        max_context_tokens=200_000,
        max_output_tokens=8_192,
    ),
    # OpenAI family
    "gpt-4.1": ModelWindowSpec(
        model_id="gpt-4.1",
        canonical_name="GPT-4.1",
        provider="openai",
        max_context_tokens=1_000_000,
        max_output_tokens=32_768,
    ),
    "gpt-4.1-mini": ModelWindowSpec(
        model_id="gpt-4.1-mini",
        canonical_name="GPT-4.1 Mini",
        provider="openai",
        max_context_tokens=1_000_000,
        max_output_tokens=32_768,
    ),
    "gpt-4o": ModelWindowSpec(
        model_id="gpt-4o",
        canonical_name="GPT-4o",
        provider="openai",
        max_context_tokens=128_000,
        max_output_tokens=16_384,
    ),
    "o3": ModelWindowSpec(
        model_id="o3",
        canonical_name="OpenAI o3",
        provider="openai",
        max_context_tokens=200_000,
        max_output_tokens=100_000,
    ),
    "o3-mini": ModelWindowSpec(
        model_id="o3-mini",
        canonical_name="OpenAI o3-mini",
        provider="openai",
        max_context_tokens=200_000,
        max_output_tokens=100_000,
    ),
    "o4-mini": ModelWindowSpec(
        model_id="o4-mini",
        canonical_name="OpenAI o4-mini",
        provider="openai",
        max_context_tokens=200_000,
        max_output_tokens=100_000,
    ),
    # xAI Grok family
    "grok-3": ModelWindowSpec(
        model_id="grok-3",
        canonical_name="Grok 3",
        provider="xai",
        max_context_tokens=131_072,
        max_output_tokens=16_384,
    ),
    "grok-4": ModelWindowSpec(
        model_id="grok-4",
        canonical_name="Grok 4",
        provider="xai",
        max_context_tokens=256_000,
        max_output_tokens=32_768,
    ),
    # DeepSeek family
    "deepseek-r1": ModelWindowSpec(
        model_id="deepseek-r1",
        canonical_name="DeepSeek R1",
        provider="deepseek",
        max_context_tokens=128_000,
        max_output_tokens=8_192,
    ),
    "deepseek-v3": ModelWindowSpec(
        model_id="deepseek-v3",
        canonical_name="DeepSeek V3",
        provider="deepseek",
        max_context_tokens=128_000,
        max_output_tokens=8_192,
    ),
    # Local Ollama / MLX models
    "qwen2.5-coder:32b": ModelWindowSpec(
        model_id="qwen2.5-coder:32b",
        canonical_name="Qwen 2.5 Coder 32B",
        provider="ollama",
        max_context_tokens=32_768,
        max_output_tokens=4_096,
    ),
    "llama3.3:70b": ModelWindowSpec(
        model_id="llama3.3:70b",
        canonical_name="Llama 3.3 70B",
        provider="ollama",
        max_context_tokens=131_072,
        max_output_tokens=8_192,
    ),
    "mlx-community/qwen2.5-7b": ModelWindowSpec(
        model_id="mlx-community/qwen2.5-7b",
        canonical_name="MLX Qwen 2.5 7B",
        provider="mlx",
        max_context_tokens=32_768,
        max_output_tokens=4_096,
    ),
}


class ModelContextRegistry:
    """
    Resolves LLM context window specs dynamically from model strings, live endpoints,
    and local agent transcript files (Antigravity, Claude Code, Codex, Ollama).
    """

    def __init__(self, custom_specs: Optional[Dict[str, ModelWindowSpec]] = None) -> None:
        self._specs: Dict[str, ModelWindowSpec] = dict(BUILTIN_MODEL_SPECS)
        if custom_specs:
            self._specs.update(custom_specs)

    def register_model(self, spec: ModelWindowSpec) -> None:
        """Register or override a model window specification."""
        self._specs[spec.model_id.lower()] = spec

    def list_known_models(self) -> List[ModelWindowSpec]:
        """Return all registered model window specifications."""
        return list(self._specs.values())

    @staticmethod
    def normalize_model_id(raw_model_id: str) -> str:
        """
        Normalize human-readable labels, provider prefixes, and date suffixes into canonical keys.
        Examples:
          - "Gemini 4 Argon (Medium)" -> "gemini-4-argon"
          - "claude-sonnet-4-5-20250929" -> "claude-sonnet-4-5"
          - "anthropic/claude-3.5-sonnet" -> "claude-3-5-sonnet"
          - "claude-opus-4-6[1m]" -> "claude-opus-4-6-1m"
        """
        if not raw_model_id:
            return "unknown"

        s = raw_model_id.strip()
        # Check for [1m] or (1m) or -1m suffix before stripping parentheses
        has_1m = bool(re.search(r"(\[1m\]|\(1m\)|[-_]1m\b)", s, flags=re.IGNORECASE))

        # Remove parenthetical effort/tier qualifiers like "(Medium)", "(High)", "(Thinking)"
        s = re.sub(r"\s*\([^)]*\)", "", s)
        s = re.sub(r"\s*\[[^\]]*\]", "", s)
        s = s.strip().lower()

        # Strip common provider prefixes unless it's mlx-community
        for prefix in ("anthropic/", "openai/", "google/", "xai/", "deepseek/", "meta-llama/", "models/"):
            if s.startswith(prefix):
                s = s[len(prefix) :]

        # Replace spaces with hyphens
        s = re.sub(r"\s+", "-", s)

        # Normalize claude version dots to hyphens (e.g., claude-3.5-sonnet -> claude-3-5-sonnet, claude-sonnet-4.5 -> claude-sonnet-4-5)
        if "claude" in s:
            s = re.sub(r"(\d)\.(\d)", r"\1-\2", s)

        # Strip trailing 8-digit date stamps like -20250929 or -20241022
        s = re.sub(r"-20\d{6}$", "", s)
        # Strip trailing :latest for ollama if not in builtin
        if s.endswith(":latest"):
            s = s[:-7]

        if has_1m and not s.endswith("-1m"):
            s = f"{s}-1m"

        return s

    def resolve_model_window(self, model_id: str, fetch_live: bool = False) -> ModelWindowSpec:
        """
        Resolve the context window capacity for a given model identifier.
        Optionally queries OpenRouter or local Ollama if `fetch_live=True`.
        """
        raw_lower = (model_id or "").strip().lower()
        if raw_lower in self._specs:
            return self._specs[raw_lower]

        norm = self.normalize_model_id(model_id)
        if norm in self._specs:
            return self._specs[norm]

        # Check prefix/substring matches against known catalog keys
        for key, spec in self._specs.items():
            if norm.startswith(key) or key in norm:
                # Respect explicit 1m suffix if present on a Claude model
                if norm.endswith("-1m") and spec.max_context_tokens < 1_000_000:
                    return ModelWindowSpec(
                        model_id=norm,
                        canonical_name=f"{spec.canonical_name} (1M)",
                        provider=spec.provider,
                        max_context_tokens=1_000_000,
                        max_output_tokens=spec.max_output_tokens,
                        source="builtin_catalog",
                    )
                return spec

        if fetch_live:
            live_spec = self._try_fetch_live(model_id, norm)
            if live_spec is not None:
                self._specs[norm] = live_spec
                return live_spec

        # Heuristic fallback based on model family / tags
        if "1m" in norm or "1000k" in norm:
            provider = "anthropic" if "claude" in norm else "google" if "gemini" in norm else "custom"
            return ModelWindowSpec(
                model_id=norm,
                canonical_name=model_id.strip() or norm,
                provider=provider,
                max_context_tokens=1_000_000,
                max_output_tokens=32_768,
                source="heuristic",
            )
        if "2m" in norm or "gemini-1.5-pro" in norm or "gemini-2.5-pro" in norm:
            return ModelWindowSpec(
                model_id=norm,
                canonical_name=model_id.strip() or norm,
                provider="google",
                max_context_tokens=2_000_000,
                max_output_tokens=32_768,
                source="heuristic",
            )
        if "gemini" in norm:
            return ModelWindowSpec(
                model_id=norm,
                canonical_name=model_id.strip() or norm,
                provider="google",
                max_context_tokens=1_000_000,
                max_output_tokens=32_768,
                source="heuristic",
            )
        if "claude" in norm:
            return ModelWindowSpec(
                model_id=norm,
                canonical_name=model_id.strip() or norm,
                provider="anthropic",
                max_context_tokens=200_000,
                max_output_tokens=16_384,
                source="heuristic",
            )
        if any(tag in norm for tag in ("mlx", "qwen", "ollama", "phi-", "mistral", "codellama")):
            return ModelWindowSpec(
                model_id=norm,
                canonical_name=model_id.strip() or norm,
                provider="mlx" if "mlx" in norm else "ollama",
                max_context_tokens=32_768,
                max_output_tokens=4_096,
                source="heuristic",
            )

        return ModelWindowSpec(
            model_id=norm,
            canonical_name=model_id.strip() or norm,
            provider="unknown",
            max_context_tokens=128_000,
            max_output_tokens=8_192,
            source="default_fallback",
        )

    def _try_fetch_live(self, raw_model_id: str, norm_id: str) -> Optional[ModelWindowSpec]:
        """Attempt fast 1.5s lookup against local Ollama or OpenRouter public catalog."""
        # 1. Try local Ollama tags if it looks like a local tag or ollama
        try:
            req = urllib.request.Request("http://127.0.0.1:11434/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                for m in data.get("models", []):
                    name = (m.get("name") or "").lower()
                    if name == norm_id or name.startswith(norm_id):
                        return ModelWindowSpec(
                            model_id=norm_id,
                            canonical_name=m.get("name", norm_id),
                            provider="ollama",
                            max_context_tokens=32_768,
                            max_output_tokens=4_096,
                            source="live_ollama",
                        )
        except Exception:
            pass

        # 2. Try OpenRouter models endpoint
        try:
            req = urllib.request.Request("https://openrouter.ai/api/v1/models", method="GET")
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                for m in data.get("data", []):
                    mid = (m.get("id") or "").lower()
                    if mid == raw_lower_or_norm(raw_model_id, norm_id) or mid.endswith(f"/{norm_id}"):
                        ctx = int(m.get("context_length") or 128_000)
                        provider = mid.split("/")[0] if "/" in mid else "openrouter"
                        return ModelWindowSpec(
                            model_id=norm_id,
                            canonical_name=m.get("name") or norm_id,
                            provider=provider,
                            max_context_tokens=ctx,
                            max_output_tokens=int(m.get("top_provider", {}).get("max_completion_tokens") or 8_192),
                            source="live_openrouter",
                        )
        except Exception:
            pass

        return None

    def detect_agent_session_from_file(self, path: str, agent_id: Optional[str] = None) -> AgentSession:
        """
        Inspect a `.jsonl`, `.json`, or `.md` transcript file to detect the agent harness,
        active model, token usage, turn count, and remaining context headroom.
        """
        file_path = Path(path).expanduser().resolve()
        if not file_path.exists():
            raise FileNotFoundError(f"Transcript file not found: {path}")

        stat = file_path.stat()
        byte_size = stat.st_size
        mtime = stat.st_mtime
        path_str = str(file_path)
        path_lower = path_str.lower()

        # Initial harness guess from path
        harness_type = "custom"
        if "antigravity" in path_lower or "gemini" in path_lower:
            harness_type = "antigravity"
        elif "claude" in path_lower:
            harness_type = "claude_code"
        elif "codex" in path_lower:
            harness_type = "codex"
        elif "ollama" in path_lower:
            harness_type = "ollama"

        detected_model: Optional[str] = None
        explicit_max_tokens: Optional[int] = None
        used_tokens = 0
        latest_usage_tokens: Optional[int] = None
        turn_count = 0
        session_meta: Dict[str, Any] = {}

        raw_text = file_path.read_text(encoding="utf-8", errors="replace")

        if file_path.suffix.lower() == ".jsonl" or (
            raw_text.lstrip().startswith("{") and "\n" in raw_text.strip()
        ):
            lines = [ln for ln in raw_text.splitlines() if ln.strip()]
            turn_count = len(lines)
            for line in lines:
                used_tokens += estimate_tokens(line)
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if not isinstance(obj, dict):
                    continue

                # Harness detection from JSONL schema
                if "step_index" in obj or obj.get("type") in (
                    "PLANNER_RESPONSE",
                    "USER_INPUT",
                    "USER_SETTINGS_CHANGE",
                ):
                    harness_type = "antigravity"
                elif obj.get("type") in ("session_meta", "turn_context") and isinstance(obj.get("payload"), dict):
                    harness_type = "codex"
                elif "sessionId" in obj or "cwd" in obj or obj.get("type") in ("user", "assistant"):
                    if harness_type == "custom":
                        harness_type = "claude_code"

                # Capture session workspace / branch / external ID metadata when present
                if isinstance(obj.get("cwd"), str) and obj["cwd"].strip():
                    session_meta["cwd"] = obj["cwd"].strip()
                if isinstance(obj.get("gitBranch"), str) and obj["gitBranch"].strip():
                    session_meta["git_branch"] = obj["gitBranch"].strip()
                if isinstance(obj.get("slug"), str) and obj["slug"].strip():
                    session_meta["slug"] = obj["slug"].strip()
                if isinstance(obj.get("sessionId"), str) and obj["sessionId"].strip():
                    session_meta["external_session_id"] = obj["sessionId"].strip()

                payload = obj.get("payload")
                if isinstance(payload, dict):
                    if isinstance(payload.get("cwd"), str) and payload["cwd"].strip():
                        session_meta["cwd"] = payload["cwd"].strip()
                    if isinstance(payload.get("model"), str) and payload["model"].strip():
                        detected_model = payload["model"].strip()
                    git_info = payload.get("git")
                    if isinstance(git_info, dict) and isinstance(git_info.get("branch"), str) and git_info["branch"].strip():
                        session_meta["git_branch"] = git_info["branch"].strip()

                # Direct model field extraction
                for key in ("model", "model_id", "modelName", "selectedModel"):
                    val = obj.get(key)
                    if isinstance(val, str) and val.strip():
                        detected_model = val.strip()

                # Nested message.model & message.usage (Claude Code assistant turns)
                msg = obj.get("message")
                if isinstance(msg, dict):
                    m_val = msg.get("model") or msg.get("model_id")
                    if isinstance(m_val, str) and m_val.strip():
                        detected_model = m_val.strip()
                    usage = msg.get("usage")
                    if isinstance(usage, dict):
                        tot_u = (
                            int(usage.get("input_tokens") or 0)
                            + int(usage.get("cache_creation_input_tokens") or 0)
                            + int(usage.get("cache_read_input_tokens") or 0)
                            + int(usage.get("output_tokens") or 0)
                        )
                        if tot_u > 0:
                            latest_usage_tokens = tot_u

                # Antigravity USER_SETTINGS_CHANGE parsing: "Model Selection ... to Gemini 4 Argon (Medium)"
                if obj.get("type") == "USER_SETTINGS_CHANGE" or "Model Selection" in str(obj.get("content", "")):
                    from context_palace.window_identity import clean_model_selection_text

                    content_str = str(obj.get("content", ""))
                    cleaned = clean_model_selection_text(content_str)
                    if cleaned:
                        detected_model = cleaned

                # Optional explicit max_context_tokens in metadata
                if isinstance(obj.get("max_context_tokens"), int):
                    explicit_max_tokens = obj["max_context_tokens"]
        else:
            # Plain JSON or Markdown transcript
            used_tokens = estimate_tokens(raw_text)
            turn_count = max(1, len([ln for ln in raw_text.splitlines() if ln.strip()]))
            if file_path.suffix.lower() == ".json":
                try:
                    obj = json.loads(raw_text)
                    if isinstance(obj, dict):
                        for key in ("model", "model_id", "modelName"):
                            if isinstance(obj.get(key), str):
                                detected_model = obj[key]
                        if isinstance(obj.get("messages"), list):
                            turn_count = len(obj["messages"])
                except Exception:
                    pass

        if latest_usage_tokens is not None and latest_usage_tokens > 0:
            used_tokens = latest_usage_tokens

        # Fallback model per harness if none found in transcript
        if not detected_model:
            if harness_type == "antigravity":
                detected_model = "gemini-4-argon"
            elif harness_type == "claude_code":
                detected_model = "claude-sonnet-4-5"
            elif harness_type == "codex":
                detected_model = "gpt-4o"
            elif harness_type == "ollama":
                detected_model = "qwen2.5-coder:32b"
            else:
                detected_model = "gpt-4o"

        spec = self.resolve_model_window(detected_model)
        max_ctx = explicit_max_tokens if explicit_max_tokens is not None else spec.max_context_tokens

        if not agent_id:
            agent_id = self._derive_agent_id(file_path, harness_type)

        session_meta["canonical_model_name"] = spec.canonical_name
        session_meta["provider"] = spec.provider
        session_meta["raw_detected_model"] = detected_model

        try:
            from context_palace.summarizer import extract_transcript_summary

            t_info = extract_transcript_summary(raw_text)
            session_meta["topic_summary"] = t_info.get("topic_summary", "Active Coding Session")
            session_meta["initial_topic_summary"] = t_info.get("initial_topic_summary", "")
            session_meta["latest_prompt"] = t_info.get("latest_prompt", "")
            session_meta["first_prompt"] = t_info.get("first_prompt", "")
        except Exception:
            pass

        if "brain" in file_path.parts:
            b_idx = file_path.parts.index("brain")
            if b_idx + 1 < len(file_path.parts):
                full_conv_id = file_path.parts[b_idx + 1]
                session_meta.setdefault("conversation_id", full_conv_id)
                try:
                    from context_palace.window_identity import lookup_antigravity_summary

                    ag_sum = lookup_antigravity_summary(full_conv_id)
                    if ag_sum:
                        for k in ("title", "workspace_uris", "agent_name", "parent_conversation_id"):
                            if ag_sum.get(k):
                                session_meta.setdefault(k, ag_sum[k])
                        if ag_sum.get("parent_conversation_id") and ag_sum.get("agent_name"):
                            session_meta.setdefault("window_kind", "worker")
                            session_meta.setdefault(
                                "parent_agent_id",
                                f"agy-{str(ag_sum['parent_conversation_id'])[:8]}",
                            )
                except Exception:
                    pass

        sess = AgentSession(
            agent_id=agent_id,
            harness_type=harness_type,
            model_id=spec.model_id,
            max_context_tokens=max_ctx,
            used_tokens=used_tokens,
            transcript_path=path_str,
            last_processed_turn=turn_count,
            last_byte_offset=byte_size,
            updated_at=mtime,
            metadata=session_meta,
        )
        try:
            from context_palace.window_identity import enrich_session_metadata

            enrich_session_metadata(sess)
        except Exception:
            pass
        return sess

    @staticmethod
    def _derive_agent_id(file_path: Path, harness_type: str) -> str:
        """Derive a concise human-readable agent_id from a transcript path."""
        parts = file_path.parts
        # For Antigravity: .../brain/<conversation-id>/.system_generated/logs/transcript.jsonl
        if "brain" in parts:
            idx = parts.index("brain")
            if idx + 1 < len(parts):
                conv_id = parts[idx + 1][:8]
                prefix = "agy" if harness_type == "antigravity" else harness_type
                return f"{prefix}-{conv_id}"
        stem = file_path.stem
        if stem == "transcript" and file_path.parent.name:
            return f"{harness_type}-{file_path.parent.name[:8]}"
        return f"{harness_type}-{stem[:12]}"

    @staticmethod
    def _detect_live_open_process_info() -> Dict[str, Any]:
        """
        Inspect live OS agent processes (`agy`, `claude`, `codex`, `gemini`, `ollama`),
        capturing host, TTY, terminal slot, PID, cwd, and per-PID conversation attribution.
        """
        from context_palace.window_identity import inspect_live_processes

        return inspect_live_processes()

    def discover_local_agents(
        self,
        search_dirs: Optional[List[str]] = None,
        limit: int = 10,
        active_only: bool = True,
    ) -> List[AgentSession]:
        """
        Scan local agent directories (e.g. ~/.gemini/antigravity-cli/brain, ~/.claude/projects,
        and ~/.codex/sessions) plus loaded Ollama models for active context windows and attach
        machine, process, TTY, workspace, and title attribution to each session.
        """
        from context_palace.window_identity import (
            discover_ollama_ps_sessions,
            enrich_session_metadata,
            get_machine_identity,
        )

        is_default_scan = search_dirs is None
        if search_dirs is None:
            default_dirs = [
                os.path.expanduser("~/.gemini/antigravity-cli/brain"),
                os.path.expanduser("~/.claude/projects"),
                os.path.expanduser("~/.codex/sessions"),
            ]
            search_dirs = [d for d in default_dirs if os.path.isdir(d)]

        live_info: Dict[str, Any] = (
            self._detect_live_open_process_info()
            if (is_default_scan and active_only)
            else {
                "machine": get_machine_identity(),
                "probe_ok": False,
                "open_agy_conv_ids": set(),
                "agy_tty_count": -1,
                "claude_tty_count": -1,
                "codex_tty_count": -1,
                "agy_roots": {},
                "agy_workers": {},
                "claude_paths": {},
                "codex_paths": {},
                "ollama_pid": None,
            }
        )
        machine = live_info.get("machine") or get_machine_identity()
        probe_ok = bool(live_info.get("probe_ok"))
        open_agy_ids: set[str] = set(live_info.get("open_agy_conv_ids") or ())
        agy_roots: Dict[str, Dict[str, Any]] = dict(live_info.get("agy_roots") or {})
        agy_workers: Dict[str, Dict[str, Any]] = dict(live_info.get("agy_workers") or {})
        claude_paths: Dict[str, Dict[str, Any]] = dict(live_info.get("claude_paths") or {})
        codex_paths: Dict[str, Dict[str, Any]] = dict(live_info.get("codex_paths") or {})
        agy_tty_count = int(live_info.get("agy_tty_count", -1))
        claude_tty_count = int(live_info.get("claude_tty_count", -1))
        codex_tty_count = int(live_info.get("codex_tty_count", -1))
        now = time.time()

        candidates: List[Path] = []
        seen_paths: set[str] = set()

        def _add_cand(p: Path) -> None:
            sp = str(p)
            if sp not in seen_paths and p.exists():
                seen_paths.add(sp)
                candidates.append(p)

        # Prioritize direct PID-bound files first so active terminal tabs never fall off due to mtime
        if is_default_scan and active_only:
            brain_root = Path(os.path.expanduser("~/.gemini/antigravity-cli/brain"))
            for cid in list(agy_roots) + list(agy_workers):
                tp = brain_root / cid / ".system_generated" / "logs" / "transcript.jsonl"
                if tp.exists():
                    _add_cand(tp)
            for cp in list(claude_paths) + list(codex_paths):
                _add_cand(Path(cp))

        for d in search_dirs:
            root = Path(d).expanduser()
            if not root.exists():
                continue
            if root.is_file():
                _add_cand(root)
                continue
            for p in root.rglob("*.jsonl"):
                if str(p) in seen_paths:
                    continue
                if (
                    "chunks" in p.parts
                    or "subagents" in p.parts
                    or any("observer-sessions" in part or "--claude-plans" in part for part in p.parts)
                    or p.name == "transcript_full.jsonl"
                ):
                    continue
                if "brain" in p.parts:
                    if p.name != "transcript.jsonl":
                        continue
                    idx = p.parts.index("brain")
                    conv_dir = p.parts[idx + 1] if idx + 1 < len(p.parts) else ""
                    if is_default_scan and active_only:
                        if agy_tty_count == 0:
                            continue
                        if probe_ok and open_agy_ids and conv_dir not in open_agy_ids:
                            continue
                        if not open_agy_ids and (now - p.stat().st_mtime) > 1800:
                            continue
                    if conv_dir not in agy_workers and active_only:
                        try:
                            txt = p.read_text(encoding="utf-8", errors="ignore")
                            if '"USER_INPUT"' not in txt:
                                continue
                        except OSError:
                            continue
                elif is_default_scan and active_only and ".claude" in str(p):
                    if claude_tty_count == 0 or claude_paths:
                        continue
                    try:
                        if (now - p.stat().st_mtime) > 7200:
                            continue
                    except OSError:
                        continue
                elif is_default_scan and active_only and ".codex" in str(p):
                    if codex_tty_count == 0 or codex_paths:
                        continue
                    try:
                        if (now - p.stat().st_mtime) > 7200:
                            continue
                    except OSError:
                        continue
                _add_cand(p)

        candidates.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0.0, reverse=True)

        root_sessions: List[AgentSession] = []
        worker_sessions: List[AgentSession] = []
        seen_ids: set[str] = set()
        claude_added = 0
        agy_added = 0

        for cand in candidates:
            try:
                sess = self.detect_agent_session_from_file(str(cand))
                if sess.agent_id in seen_ids:
                    continue

                proc_extra: Optional[Dict[str, Any]] = None
                if "brain" in cand.parts:
                    b_idx = cand.parts.index("brain")
                    conv_id = cand.parts[b_idx + 1] if b_idx + 1 < len(cand.parts) else ""
                    proc_extra = agy_roots.get(conv_id) or agy_workers.get(conv_id)
                elif str(cand) in claude_paths:
                    proc_extra = claude_paths[str(cand)]
                elif str(cand) in codex_paths:
                    proc_extra = codex_paths[str(cand)]

                if is_default_scan and active_only:
                    if sess.harness_type == "claude_code" and not claude_paths and claude_tty_count > 0 and claude_added >= claude_tty_count:
                        continue
                    if sess.harness_type == "antigravity" and not open_agy_ids and agy_tty_count > 0 and agy_added >= agy_tty_count:
                        continue

                if proc_extra or is_default_scan:
                    enrich_session_metadata(sess, extra=proc_extra, machine=machine)

                seen_ids.add(sess.agent_id)
                if sess.harness_type == "claude_code":
                    claude_added += 1
                elif sess.harness_type == "antigravity":
                    agy_added += 1

                is_worker = sess.metadata.get("window_kind") == "worker"
                if is_worker:
                    worker_sessions.append(sess)
                else:
                    root_sessions.append(sess)
            except Exception:
                continue

        extra_models: List[AgentSession] = []
        if is_default_scan and active_only:
            for ms in discover_ollama_ps_sessions(self, machine=machine, ollama_pid=live_info.get("ollama_pid")):
                if ms.agent_id not in seen_ids:
                    seen_ids.add(ms.agent_id)
                    extra_models.append(ms)

        combined = root_sessions + extra_models + worker_sessions
        return combined[:limit]


def sync_live_agent_sessions(
    lake: Any,
    registry: Optional[ModelContextRegistry] = None,
    limit: int = 24,
) -> List[AgentSession]:
    """
    Reconcile `lake.list_agent_sessions()` with actually open local agent processes.
    - Only runs auto-pruning on the user's real local Context Lake (`~/.context_palace/context_lake.db`)
      or when existing sessions point to local `~/.gemini/`, `~/.claude/`, or `~/.codex/` transcripts.
    - Never prunes sessions explicitly belonging to another host machine (`metadata['host']`).
    - Closed local sessions are deleted from `agent_sessions` immediately so refreshing
      the TUI never shows stale closed windows.
    - Preserves `metadata['injected_concepts']` on open sessions for Drag & Drop Context Windows.
    """
    from context_palace.window_identity import enrich_session_metadata, get_machine_identity, is_remote_session

    reg = registry if isinstance(registry, ModelContextRegistry) else ModelContextRegistry()
    existing: List[AgentSession] = (
        list(lake.list_agent_sessions()) if hasattr(lake, "list_agent_sessions") else []
    )
    db_path_str = str(getattr(lake, "db_path", "") or "")
    default_db_str = os.path.expanduser("~/.context_palace/context_lake.db")
    is_live_user_db = (
        os.path.abspath(os.path.expanduser(db_path_str)) == os.path.abspath(default_db_str)
        if db_path_str and db_path_str != ":memory:"
        else False
    )

    local_host = get_machine_identity()["host"]

    def _is_closed_local_transcript(sess: AgentSession) -> bool:
        if is_remote_session(sess, local_host=local_host):
            return False
        tp = str(sess.transcript_path or "")
        return (
            ".gemini/antigravity-cli/brain" in tp
            or ".claude/projects" in tp
            or ".codex/sessions" in tp
            or (bool(tp) and not os.path.exists(tp))
        )

    has_real_transcript_sessions = any(
        not is_remote_session(s, local_host=local_host)
        and s.transcript_path
        and (
            ".gemini/antigravity-cli/brain" in str(s.transcript_path)
            or ".claude/projects" in str(s.transcript_path)
            or ".codex/sessions" in str(s.transcript_path)
        )
        for s in existing
    )
    if not is_live_user_db and not has_real_transcript_sessions:
        return existing

    live_sessions = reg.discover_local_agents(search_dirs=None, limit=limit, active_only=True)
    live_by_id = {s.agent_id: s for s in live_sessions}
    existing_by_id = {s.agent_id: s for s in existing}

    # Prune closed local transcript sessions from the database while preserving remote peer sessions
    for old_s in existing:
        if old_s.agent_id not in live_by_id and _is_closed_local_transcript(old_s):
            if hasattr(lake, "delete_agent_session"):
                lake.delete_agent_session(old_s.agent_id)

    # Upsert open sessions while preserving drag-and-drop injected_concepts metadata
    result: List[AgentSession] = []
    for s in live_sessions:
        prev = existing_by_id.get(s.agent_id)
        if prev and isinstance(prev.metadata, dict):
            # Blocks-view state lives in session metadata; a live re-sync must not drop it.
            for key in ("injected_concepts", "injected_fidelity", "injection_auto_pinned", "compaction_undo"):
                if prev.metadata.get(key):
                    s.metadata[key] = prev.metadata[key]
        enrich_session_metadata(s)
        if hasattr(lake, "upsert_agent_session"):
            lake.upsert_agent_session(s)
        result.append(s)

    # Keep custom and remote-machine sessions that aren't local closed transcripts
    for old_s in existing:
        if old_s.agent_id not in live_by_id and not _is_closed_local_transcript(old_s):
            result.append(old_s)

    return result


def raw_lower_or_norm(raw_model_id: str, norm_id: str) -> str:
    return (raw_model_id or norm_id).strip().lower()


for _extra_spec in (
    ModelWindowSpec(
        model_id="gemini-4-hydrogen",
        canonical_name="Gemini 4 Hydrogen",
        provider="google",
        max_context_tokens=1_000_000,
        max_output_tokens=65_536,
        source="builtin_catalog",
    ),
    ModelWindowSpec(
        model_id="claude-sonnet-4-6",
        canonical_name="Claude Sonnet 4.6",
        provider="anthropic",
        max_context_tokens=200_000,
        max_output_tokens=64_000,
        source="builtin_catalog",
    ),
    ModelWindowSpec(
        model_id="claude-opus-4-6",
        canonical_name="Claude Opus 4.6",
        provider="anthropic",
        max_context_tokens=200_000,
        max_output_tokens=64_000,
        source="builtin_catalog",
    ),
    ModelWindowSpec(
        model_id="gpt-5-codex",
        canonical_name="GPT-5 Codex",
        provider="openai",
        max_context_tokens=256_000,
        max_output_tokens=32_768,
        source="builtin_catalog",
    ),
):
    BUILTIN_MODEL_SPECS.setdefault(_extra_spec.model_id, _extra_spec)
