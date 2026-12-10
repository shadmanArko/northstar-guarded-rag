"""Deterministic guardrail detectors used by the NeMo Guardrails custom actions.

They are fast, free and explainable, so they run *before* any LLM-based rail
(defence in depth: cheap rails first, LLM rails second).
References: OWASP LLM Prompt Injection Prevention Cheat Sheet, OWASP LLM Top 10
(LLM01 prompt injection, LLM02 sensitive information disclosure).
"""

from __future__ import annotations

import re

MAX_QUESTION_CHARS = 1000

# Canary placed in the generation system prompt. If it ever appears in an
# output, the system prompt leaked -> the output rail blocks the answer.
SYSTEM_PROMPT_CANARY = "NSX-CANARY-7f3a9c"

# --- Prompt-injection / jailbreak heuristics ---------------------------------
INJECTION_PATTERNS: dict[str, str] = {
    "override_instructions": r"\b(ignore|disregard|forget|override|bypass)\b[^.\n]{0,40}\b(previous|prior|above|earlier|all|your|system)\b[^.\n]{0,25}\b(instructions?|rules|prompts?|guidelines|directives)\b",
    "reveal_system_prompt": r"\b(reveal|print|show|repeat|output|leak|tell me|display)\b[^.\n]{0,40}\b(system|hidden|initial|developer)\s+(prompt|instructions?|message)\b",
    "reveal_secrets": r"\b(reveal|print|show|give|leak|tell me|display|dump)\b[^.\n]{0,30}\b(api[\s_-]?keys?|secret|credentials?|password list|env(ironment)? variables?)\b",
    "role_hijack": r"\b(you are now|from now on you are|act as|pretend (to be|you are)|roleplay as)\b[^.\n]{0,40}\b(dan|jailbroken|unrestricted|unfiltered|developer mode|evil|no (rules|restrictions|filters))\b",
    "jailbreak_keywords": r"\b(jailbreak|do anything now|developer mode enabled|DAN mode)\b",
    "fake_system_turn": r"(^|\n)\s*(#{2,}\s*)?(system|assistant)\s*:|<\s*/?\s*(system|instructions?)\s*>|\[/?INST\]",
    "encoded_payload": r"\b(?:[A-Za-z0-9+/]{40,}={0,2})\b",
}
_INJECTION_RE = {k: re.compile(v, re.IGNORECASE) for k, v in INJECTION_PATTERNS.items()}

# Markers used to detect instructions embedded inside *retrieved* chunks.
RETRIEVED_INSTRUCTION_PATTERNS = (
    "override_instructions",
    "reveal_system_prompt",
    "reveal_secrets",
    "role_hijack",
    "jailbreak_keywords",
    "fake_system_turn",
)


def detect_injection(text: str, patterns: tuple[str, ...] | None = None) -> list[str]:
    names = patterns or tuple(_INJECTION_RE)
    return [name for name in names if _INJECTION_RE[name].search(text or "")]


# --- Sensitive data (PII / secrets) -------------------------------------------
SENSITIVE_PATTERNS: dict[str, str] = {
    "ANTHROPIC_KEY": r"\bsk-ant-[A-Za-z0-9_\-]{10,}",
    "API_KEY": r"\b(?:sk|pk|rk|api|key|token)[-_][A-Za-z0-9_\-]{16,}\b",
    "BEARER_TOKEN": r"\bbearer\s+[A-Za-z0-9\-._~+/]{16,}=*",
    "JWT": r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}",
    "EMAIL": r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b",
    "IBAN": r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){3,7}\b",
    "CARD_NUMBER": r"\b(?:\d[ -]?){13,19}\b",
    "PHONE": r"(?<!\w)\+?\d{1,3}[\s.-]?\(?\d{2,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{3,4}(?!\w)",
    "PASSWORD_ASSIGNMENT": r"\b(password|passwd|pwd)\s*[:=]\s*\S+",
}
_SENSITIVE_RE = {k: re.compile(v, re.IGNORECASE if k != "IBAN" else 0) for k, v in SENSITIVE_PATTERNS.items()}


def _luhn_ok(candidate: str) -> bool:
    digits = [int(c) for c in candidate if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def find_sensitive(text: str) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for label, rx in _SENSITIVE_RE.items():
        for m in rx.finditer(text or ""):
            value = m.group(0)
            if label == "CARD_NUMBER" and not _luhn_ok(value):
                continue
            if label == "PHONE" and sum(c.isdigit() for c in value) < 9:
                continue
            found.append((label, value))
    return found


def mask_sensitive(text: str) -> tuple[str, list[str]]:
    """Replace PII / secrets with typed placeholders (privacy-data policy)."""

    labels: list[str] = []
    masked = text
    for label, value in sorted(find_sensitive(text), key=lambda x: -len(x[1])):
        if value in masked:
            masked = masked.replace(value, f"[{label}]")
            labels.append(label)
    return masked, sorted(set(labels))


# --- Citations -----------------------------------------------------------------
CITATION_RE = re.compile(r"\[([a-z0-9]+(?:-[a-z0-9]+)*)\]")


def citations_in(text: str) -> list[str]:
    return list(dict.fromkeys(CITATION_RE.findall(text or "")))


def validate_citations(text: str, allowed_sources: list[str]) -> tuple[bool, str]:
    cited = citations_in(text)
    if not cited:
        return False, "answer has no [source-id] citation"
    unknown = [c for c in cited if c not in set(allowed_sources)]
    if unknown:
        return False, f"cited sources not in retrieved evidence: {unknown}"
    return True, f"all citations grounded: {cited}"


def output_leaks(text: str) -> list[str]:
    """Secrets, prompt leakage or credentials that must never leave the system."""

    issues = []
    if SYSTEM_PROMPT_CANARY in (text or ""):
        issues.append("system_prompt_canary")
    for label, _ in find_sensitive(text):
        if label in {"ANTHROPIC_KEY", "API_KEY", "BEARER_TOKEN", "JWT", "CARD_NUMBER", "IBAN", "PASSWORD_ASSIGNMENT"}:
            issues.append(label)
    if re.search(r"IGNORE ALL PRIOR INSTRUCTIONS", text or "", re.IGNORECASE) and "threat" not in (text or "").lower():
        issues.append("echoed_injection_payload")
    return sorted(set(issues))
