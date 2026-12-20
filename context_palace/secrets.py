"""
Secrets-in-transit bridge for Context Palace.

Stores ONLY non-sensitive secret locator metadata (`env_var`, `service`, `account`,
`provider`, `ref`, `fingerprint`) inside `ConceptNode(category="secret")` blocks,
scrubs all lake/transcript/capsule writes through `zero-exposure-secret-gateway`,
and brokers live secret fetching and single-subprocess execution without persisting
or exposing raw secret values.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

_GATEWAY_MOD = None
_GATEWAY_MISS_ENV: Optional[str] = None


def _load_gateway():
    """Import zero_exposure_secret_gateway.core from env or sibling checkout if needed."""
    global _GATEWAY_MOD, _GATEWAY_MISS_ENV
    if _GATEWAY_MOD is not None:
        return _GATEWAY_MOD

    env_path = os.environ.get("ZERO_EXPOSURE_GATEWAY_PATH", "").strip()
    if _GATEWAY_MISS_ENV is not None and _GATEWAY_MISS_ENV == env_path:
        return None

    try:
        from zero_exposure_secret_gateway import core as gw_core
        _GATEWAY_MOD = gw_core
        _GATEWAY_MISS_ENV = None
        return _GATEWAY_MOD
    except ModuleNotFoundError:
        pass

    candidates: List[Path] = []
    if env_path:
        candidates.append(Path(env_path).expanduser())
    here = Path(__file__).resolve()
    for parent in here.parents[2:5]:
        candidates.append(parent / "zero-exposure-secret-gateway")
    candidates.append(Path.home() / "dev" / "zero-exposure-secret-gateway")

    for cand in candidates:
        if (cand / "zero_exposure_secret_gateway" / "__init__.py").is_file():
            cand_str = str(cand)
            if cand_str not in sys.path:
                sys.path.insert(0, cand_str)
            try:
                from zero_exposure_secret_gateway import core as gw_core
                _GATEWAY_MOD = gw_core
                _GATEWAY_MISS_ENV = None
                return _GATEWAY_MOD
            except Exception:
                continue
    _GATEWAY_MISS_ENV = env_path
    return None


# Minimal defensive fallback when the external gateway package is unavailable.
_FALLBACK_PATTERNS = [
    ("PRIVATE_KEY", re.compile(r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----[\s\S]+?-----END (?:[A-Z ]+ )?PRIVATE KEY-----")),
    ("ANTHROPIC_KEY", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("OPENROUTER_KEY", re.compile(r"\bsk-or-v1-[A-Za-z0-9]{20,}\b")),
    ("OPENAI_KEY", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("STRIPE_OR_CLERK_KEY", re.compile(r"\b(?:sk|rk|whsec)_(?:live|test)_[A-Za-z0-9]{16,}\b")),
    ("GITHUB_PAT", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{40,})\b")),
    ("SLACK_TOKEN", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{16,}\b")),
    ("AWS_ACCESS_KEY", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("GOOGLE_API_KEY", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")),
    ("BEARER_TOKEN", re.compile(r"\bBearer\s+([A-Za-z0-9._~+/-]{16,}=*)")),
    ("URL_CREDENTIALS", re.compile(r"(?<=://)[^/\s:@]+:[^/\s@]{4,}(?=@)")),
    ("ASSIGNED_SECRET", re.compile(
        r"[A-Z0-9_](?:KEY|SECRET|TOKEN|PASSWORD|PASSWD|PWD)[\"']?\s*[=:]\s*[\"']?([^\s'\"<$]{8,})"
    )),
]

_SAFE_HANDLES = ("<REDACTED_", "sha256:", "keychain:", "env:", "railway:", "vercel:", "op://")
_ALLOWED_SECRET_BLOCK_KEYS = (
    "kind",
    "env_var",
    "service",
    "account",
    "provider",
    "ref",
    "fingerprint",
    "project",
    "environment",
    "description",
)


def compute_fingerprint(value: str) -> str:
    """Return a non-reversible `sha256:<8hex>` fingerprint for a value."""
    gw = _load_gateway()
    if gw is not None and hasattr(gw, "compute_secret_receipt"):
        return gw.compute_secret_receipt(value)["fingerprint"]
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:8]
    return f"sha256:{digest}"


def scan_text(text: str) -> Dict[str, Any]:
    """Scan text for accidental secrets and return `{has_leaks, leak_count, detections, redacted_text}`."""
    if not text:
        return {"has_leaks": False, "leak_count": 0, "detections": [], "redacted_text": text}
    gw = _load_gateway()
    if gw is not None and hasattr(gw, "scan_and_redact_trajectory"):
        return gw.scan_and_redact_trajectory(text)

    redacted = text
    detections: List[Dict[str, str]] = []
    for label, pattern in _FALLBACK_PATTERNS:
        chunks: List[str] = []
        cursor = 0
        changed = False
        for m in pattern.finditer(redacted):
            grp = 1 if m.re.groups else 0
            s, e = m.span(grp)
            raw = m.group(grp)
            if not raw or "<REDACTED_" in raw or raw.startswith(_SAFE_HANDLES):
                continue
            if label == "ASSIGNED_SECRET" and redacted[e:].startswith("<REDACTED_") and "://" in raw:
                continue
            fp = compute_fingerprint(raw)
            chunks.append(redacted[cursor:s])
            chunks.append(f"<REDACTED_{label}:{fp}>")
            cursor = e
            changed = True
            detections.append({"type": label, "fingerprint": fp, "length": str(len(raw))})
        if changed:
            chunks.append(redacted[cursor:])
            redacted = "".join(chunks)
    return {
        "has_leaks": len(detections) > 0,
        "leak_count": len(detections),
        "detections": detections,
        "redacted_text": redacted,
    }


def scrub_text(text: str, known_values: Optional[List[str]] = None) -> str:
    """Scrub known secret values and leaked patterns from a string."""
    if not text:
        return text
    gw = _load_gateway()
    if gw is not None and hasattr(gw, "scrub_text"):
        return gw.scrub_text(text, known_values=known_values)

    cleaned = text
    if known_values:
        unique = sorted({v for v in known_values if v and len(v) >= 4}, key=len, reverse=True)
        if unique:
            receipts = {v: f"<REDACTED_VALUE:{compute_fingerprint(v)}>" for v in unique}
            pat = re.compile("|".join(re.escape(v) for v in unique))
            cleaned = pat.sub(lambda m: receipts[m.group(0)], cleaned)
    return scan_text(cleaned)["redacted_text"]


def scrub_metadata(obj: Any, known_values: Optional[List[str]] = None) -> Any:
    """Recursively scrub strings inside nested metadata structures without mutating callers."""
    if isinstance(obj, str):
        return scrub_text(obj, known_values=known_values)
    if isinstance(obj, list):
        return [scrub_metadata(v, known_values=known_values) for v in obj]
    if isinstance(obj, tuple):
        return [scrub_metadata(v, known_values=known_values) for v in obj]
    if isinstance(obj, dict):
        return {
            (scrub_text(k, known_values=known_values) if isinstance(k, str) else k): scrub_metadata(
                v, known_values=known_values
            )
            for k, v in obj.items()
        }
    return obj


def _try_parse_ref(ref: str) -> Optional[Dict[str, Optional[str]]]:
    gw = _load_gateway()
    if gw is not None and hasattr(gw, "parse_secret_ref"):
        try:
            return gw.parse_secret_ref(ref)
        except Exception:
            return None
    if not isinstance(ref, str) or ":" not in ref:
        return None
    scheme = ref.split(":", 1)[0].strip().lower()
    if scheme in ("keychain", "env", "railway", "vercel", "op"):
        return {"provider": scheme, "ref": ref.strip()}
    return None


def build_secret_block_payload(
    *,
    env_var: str,
    service: str = "",
    account: str = "",
    provider: str = "",
    ref: str = "",
    fingerprint: str = "",
    project: str = "",
    environment: str = "",
    description: str = "",
) -> Dict[str, Any]:
    """Construct the canonical non-sensitive metadata payload stored in a secret block."""
    parsed = _try_parse_ref(ref) if ref else None
    resolved_provider = provider or (parsed.get("provider") if parsed else "") or ""
    if resolved_provider and resolved_provider not in ("keychain", "env", "railway", "vercel", "op", "redacted"):
        resolved_provider = "custom"

    payload: Dict[str, Any] = {
        "kind": "secret_ref",
        "env_var": scrub_text((env_var or "").strip()),
        "service": scrub_text((service or "").strip()),
        "account": scrub_text((account or "").strip()),
        "provider": resolved_provider,
        "ref": scrub_text((ref or "").strip()) if parsed or not ref else "",
        "fingerprint": (fingerprint or "").strip(),
    }
    if project:
        payload["project"] = scrub_text(project.strip())
    if environment:
        payload["environment"] = scrub_text(environment.strip())
    if description:
        payload["description"] = scrub_text(description.strip())
    return payload


def parse_secret_block_value(value: str) -> Optional[Dict[str, Any]]:
    """Parse a secret block's JSON `active_value` if it conforms to `secret_ref`, else None."""
    if not value or not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw.startswith("{"):
        return None
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict) or data.get("kind") != "secret_ref":
        return None
    cleaned: Dict[str, Any] = {}
    for k in _ALLOWED_SECRET_BLOCK_KEYS:
        if k in data and data[k] is not None:
            v = data[k]
            cleaned[k] = scrub_text(v) if isinstance(v, str) else v
    return cleaned


def format_secret_block_line(node_or_name: Any, value: Optional[str] = None) -> str:
    """Render a compact, model-safe single-line representation of a secret block."""
    if value is None and not isinstance(node_or_name, str):
        name = str(getattr(node_or_name, "canonical_name", "secret"))
        val = str(getattr(node_or_name, "active_value", ""))
    else:
        name = str(node_or_name)
        val = str(value or "")

    parsed = parse_secret_block_value(val)
    if not parsed:
        return scrub_text(val or name)

    parts: List[str] = []
    env_var = parsed.get("env_var") or name.upper()
    parts.append(env_var)
    if parsed.get("service"):
        parts.append(f"service={parsed['service']}")
    if parsed.get("account"):
        parts.append(f"acct={parsed['account']}")
    if parsed.get("ref"):
        parts.append(f"ref={parsed['ref']}")
    if parsed.get("fingerprint"):
        parts.append(parsed["fingerprint"])
    return " · ".join(parts)


def sanitize_secret_node_value(
    canonical_name: str,
    value: str,
    summary: str = "",
) -> Tuple[str, str]:
    """
    Enforce the invariant that `category == 'secret'` ConceptNodes NEVER store a raw secret.

    - If `value` is already a `secret_ref` JSON dict, strip unexpected keys, scrub strings, and keep it.
    - If `value` is a valid secret URI (`keychain:...`, `env:...`, `railway:...`, `vercel:...`, `op://...`),
      wrap it into a `secret_ref` JSON payload.
    - Otherwise treat `value` as potentially sensitive raw material: discard the secret itself and
      store ONLY its non-reversible `sha256:...` fingerprint inside a `secret_ref` payload.
    """
    cleaned_summary = scrub_text(summary or "", [value] if value else None)

    parsed_existing = parse_secret_block_value(value)
    if parsed_existing is not None:
        raw_fp = parsed_existing.get("fingerprint", "")
        if raw_fp and not str(raw_fp).startswith("sha256:"):
            parsed_existing["fingerprint"] = compute_fingerprint(str(raw_fp))
        if not parsed_existing.get("env_var"):
            parsed_existing["env_var"] = re.sub(r"[^A-Za-z0-9_]+", "_", canonical_name).upper().strip("_")
        # Rebuild strictly from allowed non-secret keys
        payload = build_secret_block_payload(
            env_var=str(parsed_existing.get("env_var", "")),
            service=str(parsed_existing.get("service", "")),
            account=str(parsed_existing.get("account", "")),
            provider=str(parsed_existing.get("provider", "")),
            ref=str(parsed_existing.get("ref", "")),
            fingerprint=str(parsed_existing.get("fingerprint", "")),
            project=str(parsed_existing.get("project", "")),
            environment=str(parsed_existing.get("environment", "")),
            description=str(parsed_existing.get("description", "")),
        )
        out_json = json.dumps(payload, sort_keys=True)
        out_summary = cleaned_summary or format_secret_block_line(canonical_name, out_json)
        return out_json, scrub_text(out_summary)

    raw_val = (value or "").strip()
    inferred_env = re.sub(r"[^A-Za-z0-9_]+", "_", canonical_name).upper().strip("_")
    ref_info = _try_parse_ref(raw_val)
    if ref_info is not None:
        payload = build_secret_block_payload(
            env_var=ref_info.get("key") or ref_info.get("name") or inferred_env,
            service=ref_info.get("service") or "",
            account=ref_info.get("account") or "",
            provider=ref_info.get("provider") or "",
            ref=raw_val,
            fingerprint="",
            project=ref_info.get("project") or "",
            environment=ref_info.get("environment") or "",
        )
        out_json = json.dumps(payload, sort_keys=True)
        out_summary = cleaned_summary or format_secret_block_line(canonical_name, out_json)
        return out_json, scrub_text(out_summary)

    # Anything else passed to a secret block is replaced strictly by a fingerprint.
    fp = ""
    if raw_val:
        if raw_val.startswith("sha256:") and " " not in raw_val:
            fp = raw_val
        elif raw_val.startswith("<REDACTED_") and ":sha256:" in raw_val:
            fp = "sha256:" + raw_val.split(":sha256:", 1)[1].rstrip(">")
        else:
            fp = compute_fingerprint(raw_val)

    payload = build_secret_block_payload(
        env_var=inferred_env,
        service="",
        account="",
        provider="redacted" if fp else "",
        ref="",
        fingerprint=fp,
    )
    out_json = json.dumps(payload, sort_keys=True)
    out_summary = cleaned_summary or format_secret_block_line(canonical_name, out_json)
    return out_json, scrub_text(out_summary, [value] if value else None)


def list_secret_blocks(lake: Any) -> List[Dict[str, Any]]:
    """Return metadata dicts for all active `category == 'secret'` blocks in the Context Lake."""
    nodes = lake.list_concepts(include_tombstoned=False) if hasattr(lake, "list_concepts") else []
    results: List[Dict[str, Any]] = []
    for n in nodes:
        if getattr(n, "category", "") != "secret":
            continue
        meta = parse_secret_block_value(getattr(n, "active_value", "")) or {}
        results.append({
            "node_id": getattr(n, "node_id", ""),
            "canonical_name": getattr(n, "canonical_name", ""),
            "pinned": bool(getattr(n, "pinned", False)),
            "env_var": meta.get("env_var", ""),
            "service": meta.get("service", ""),
            "account": meta.get("account", ""),
            "provider": meta.get("provider", ""),
            "ref": meta.get("ref", ""),
            "fingerprint": meta.get("fingerprint", ""),
            "summary": getattr(n, "summary", ""),
        })
    return results


def register_secret_block(
    lake: Any,
    *,
    canonical_name: Optional[str] = None,
    env_var: str = "",
    service: str = "",
    account: str = "",
    ref: str = "",
    project: str = "",
    environment: str = "",
    description: str = "",
    store_in_keychain: bool = False,
    keychain_service: str = "",
    secret_value: Optional[str] = None,
    prompt_fn: Optional[Callable[[str], str]] = None,
    runner: Optional[Callable[..., Any]] = None,
    verify: bool = True,
    pinned: bool = False,
    source_agent_id: str = "operator",
    confidence: float = 0.95,
) -> Dict[str, Any]:
    """
    Create or update a `secret` ConceptNode holding ONLY non-sensitive locator metadata.

    When `store_in_keychain=True`, prompts for the secret via hidden input (or `prompt_fn`)
    and saves it to macOS Keychain via `security -i` so the value never enters Context Palace
    storage, LLM transcripts, or process `argv`.
    """
    gw = _load_gateway()
    resolved_env = env_var.strip()
    if not resolved_env and gw is not None and hasattr(gw, "resolve_secret_intent"):
        desc = description or service or canonical_name or "API key"
        intent = gw.resolve_secret_intent(description=desc, project=project or None, service=service or None)
        if canonical_name or description or service:
            resolved_env = intent.get("recommended_key", "")
    if not resolved_env and canonical_name:
        resolved_env = re.sub(r"[^A-Za-z0-9_]+", "_", canonical_name).upper().strip("_")

    fingerprint = ""
    check_result: Optional[Dict[str, Any]] = None
    provider = ""

    if store_in_keychain:
        if gw is None or not hasattr(gw, "store_secret_in_keychain"):
            raise RuntimeError("zero-exposure-secret-gateway keychain helper is unavailable")
        kc_svc = keychain_service.strip()
        if not kc_svc:
            if ref.startswith("keychain:"):
                parsed_kc = gw.parse_secret_ref(ref)
                kc_svc = parsed_kc.get("service") or ""
                if not account and parsed_kc.get("account"):
                    account = parsed_kc["account"] or ""
            else:
                kc_svc = (canonical_name or service or resolved_env or "context-palace-secret").lower().replace("_", "-")
        kc_res = gw.store_secret_in_keychain(
            service=kc_svc,
            account=account or None,
            secret_value=secret_value,
            prompt_fn=prompt_fn,
            runner=runner,
        )
        ref = kc_res["ref"]
        provider = "keychain"
        fingerprint = kc_res["fingerprint"]
        account = kc_res.get("account", account)
        check_result = {"ok": True, "ref": ref, "provider": "keychain", "fingerprint": fingerprint, "length": kc_res["length"]}
    elif ref:
        parsed = _try_parse_ref(ref)
        if parsed is None:
            raise ValueError(f"Unsupported or invalid secret reference: {ref!r}")
        provider = parsed.get("provider") or ""
        if not resolved_env:
            resolved_env = parsed.get("key") or parsed.get("name") or ""
        if not account and parsed.get("account"):
            account = parsed["account"] or ""
        if not service and parsed.get("service"):
            service = parsed["service"] or ""
        if verify and gw is not None and hasattr(gw, "check_secret_ref"):
            check_result = gw.check_secret_ref(ref, runner=runner)
            if check_result.get("ok"):
                fingerprint = check_result.get("fingerprint", "")

    block_name = canonical_name or (resolved_env.lower() if resolved_env else f"secret_{service or 'item'}".lower())
    block_name = scrub_text(block_name.strip().replace(" ", "_"))
    payload = build_secret_block_payload(
        env_var=resolved_env,
        service=service,
        account=account,
        provider=provider,
        ref=ref,
        fingerprint=fingerprint,
        project=project,
        environment=environment,
        description=description,
    )
    value_json = json.dumps(payload, sort_keys=True)
    summary_text = format_secret_block_line(block_name, value_json)

    existing = lake.get_concept(block_name) if hasattr(lake, "get_concept") else None
    if existing is not None:
        node = lake.update_concept(
            existing.node_id,
            value_json,
            summary=summary_text,
            confidence=confidence,
            source_agent_id=source_agent_id,
            provenance_type="operator_crud",
            pinned=pinned if pinned else None,
            category="secret",
            canonical_name=block_name,
        )
    else:
        node = lake.create_concept(
            canonical_name=block_name,
            category="secret",
            value=value_json,
            summary=summary_text,
            confidence=confidence,
            source_agent_id=source_agent_id,
            provenance_type="operator_crud",
            pinned=pinned,
        )

    return {
        "node_id": getattr(node, "node_id", ""),
        "canonical_name": getattr(node, "canonical_name", block_name),
        "category": "secret",
        "metadata": payload,
        "summary": getattr(node, "summary", summary_text),
        "check": check_result,
    }


def check_secret_block(
    lake: Any,
    name_or_id: str,
    runner: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Verify a registered `secret` block's reference without revealing the secret value."""
    node = lake.get_concept(name_or_id) if hasattr(lake, "get_concept") else None
    if node is None:
        raise KeyError(f"Secret block not found: {name_or_id!r}")
    if getattr(node, "category", "") != "secret":
        raise ValueError(f"Concept '{node.canonical_name}' has category '{node.category}', not 'secret'")

    meta = parse_secret_block_value(node.active_value) or {}
    ref = meta.get("ref", "")
    if not ref:
        return {
            "ok": False,
            "canonical_name": node.canonical_name,
            "env_var": meta.get("env_var", ""),
            "error": "No secret reference URI is attached to this block",
        }

    gw = _load_gateway()
    if gw is None or not hasattr(gw, "check_secret_ref"):
        raise RuntimeError("zero-exposure-secret-gateway check helper is unavailable")

    res = gw.check_secret_ref(ref, runner=runner)
    recorded_fp = meta.get("fingerprint", "")
    out = {
        **res,
        "canonical_name": node.canonical_name,
        "env_var": meta.get("env_var", ""),
        "recorded_fingerprint": recorded_fp,
        "matches_recorded": (res.get("fingerprint") == recorded_fp) if (res.get("ok") and recorded_fp) else None,
    }
    return out


def exec_with_secret_blocks(
    lake: Any,
    command: List[str],
    secret_specs: Optional[List[str]] = None,
    bindings: Optional[Dict[str, str]] = None,
    runner: Optional[Callable[..., Any]] = None,
    cwd: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Resolve one or more `secret` blocks (`canonical_name` or `ENV_VAR=canonical_name`)
    and/or explicit `bindings`, fetch their secrets strictly in memory, inject into
    one child subprocess, and scrub stdout/stderr.
    """
    gw = _load_gateway()
    if gw is None or not hasattr(gw, "exec_with_secrets"):
        raise RuntimeError("zero-exposure-secret-gateway exec helper is unavailable")

    resolved_bindings: Dict[str, str] = {}
    for spec in secret_specs or []:
        if "=" in spec and _try_parse_ref(spec.split("=", 1)[1]) is not None:
            env_k, ref_v = spec.split("=", 1)
            resolved_bindings[env_k.strip()] = ref_v.strip()
            continue

        if "=" in spec:
            target_env, block_key = spec.split("=", 1)
            target_env = target_env.strip()
            block_key = block_key.strip()
        else:
            target_env = ""
            block_key = spec.strip()

        node = lake.get_concept(block_key) if hasattr(lake, "get_concept") else None
        if node is None:
            raise KeyError(f"Secret block not found: {block_key!r}")
        if getattr(node, "category", "") != "secret":
            raise ValueError(f"Concept '{node.canonical_name}' is not a secret block")
        meta = parse_secret_block_value(node.active_value) or {}
        ref = meta.get("ref", "")
        if not ref:
            raise ValueError(f"Secret block '{node.canonical_name}' has no ref URI configured")
        env_var = target_env or meta.get("env_var") or re.sub(r"[^A-Za-z0-9_]+", "_", node.canonical_name).upper()
        resolved_bindings[env_var] = ref

    if bindings:
        resolved_bindings.update(bindings)

    if not resolved_bindings:
        raise ValueError("No secret blocks or bindings supplied for exec")

    return gw.exec_with_secrets(command, resolved_bindings, runner=runner, cwd=cwd)
