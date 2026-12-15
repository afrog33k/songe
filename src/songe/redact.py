"""Secrets out of anything Songe keeps or sends: keys, tokens, passwords.

Used where text leaves the machine (songe.cloud, which also hides the home
folder) and where Songe keeps what it learned: Reading's lessons, Quick Dream
notes and Deep Dream practice scenes. A secret pasted into a conversation is
never learned. Redaction errs on the side of removing too much: a lost token
costs a little context, a learned one can come back in an answer.
"""

from __future__ import annotations

import re

MARK = "[REDACTED]"

# Whole tokens recognisable by their shape. Order matters only for overlap:
# PEM blocks first (they contain base64 that other patterns could split).
TOKENS = [
    # PEM private keys (RSA, EC, OPENSSH, PGP, ...), whole block.
    re.compile(
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----.*?-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----",
        re.S,
    ),
    # A PEM header whose end was cut off (even mid-header without closing dashes): everything after it.
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?(?:-*)\Z|-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----.*\Z", re.S),
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?"),
    # OpenAI, Anthropic, OpenRouter and most "sk-" style keys.
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"),
    # Stripe-style live/test keys.
    re.compile(r"\b(?:sk|rk|pk)_(?:live|test)_[A-Za-z0-9]{16,}"),
    # GitHub tokens (classic and fine-grained).
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"),
    # GitLab personal access tokens.
    re.compile(r"\bglpat-[A-Za-z0-9_\-]{20,}"),
    # AWS access key ids.
    re.compile(r"\b(?:AKIA|ASIA|AGPA|AIDA|AROA|ANPA)[0-9A-Z]{16}\b"),
    # Slack tokens and webhooks.
    re.compile(r"\bxox[abposr]-[A-Za-z0-9\-]{10,}"),
    re.compile(r"https://hooks\.slack\.com/services/[A-Za-z0-9/_\-]+"),
    # Google API keys.
    re.compile(r"\bAIza[0-9A-Za-z_\-]{35}"),
    # npm access tokens.
    re.compile(r"\bnpm_[A-Za-z0-9]{30,}"),
    # SendGrid API keys: SG.<id>.<secret>.
    re.compile(r"\bSG\.[A-Za-z0-9_\-]{16,}\.[A-Za-z0-9_\-]{16,}"),
    # Hugging Face tokens.
    re.compile(r"\bhf_[A-Za-z0-9]{30,}"),
    # JSON Web Tokens: three base64url parts, the first two JSON objects.
    re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"),
    # Credentials inside URLs: scheme://user:password@host
    re.compile(r"(?<=://)[^/\s:@]+:[^/\s@]+(?=@)"),
]

# "Authorization: Bearer abc1..." anywhere: keep the word. A credential has
# a digit; "Bearer authentication" in prose is left alone.
BEARER = re.compile(
    r"(?i)\b(bearer|basic|authorization:\s*token)(\s+)(?=[A-Za-z._~+/\-]*[0-9])([A-Za-z0-9._~+/\-]{12,}=*)"
)

# A name that says its value is secret, followed by = or : and a value.
SECRET_NAME = (
    r"[A-Za-z0-9_.\-]*(?:api[_\-]?key|secret|token|passw(?:or)?d|passwd|pwd|"
    r"credential|private[_\-]?key|access[_\-]?key|auth|dsn|session[_\-]?id|cookie)"
    r"[A-Za-z0-9_.\-]*"
)
ASSIGNMENT = re.compile(
    r"(?i)(?P<name>[\"']?\b" + SECRET_NAME + r"[\"']?)"
    r"(?P<sep>\s*(?:=|:)\s*)"
    r"(?:(?P<quote>[\"'`])(?P<qvalue>[^\"'`\n]+)|(?P<value>[^\s\"'`,;#)}\]]+))"
)

# A value that reads as code, not a secret: a dotted identifier with no
# digits (self.token, os.environ, None, true), a number, or a call.
CODE_LIKE = re.compile(r"(?:[A-Za-z_][A-Za-z_]*)(?:\.[A-Za-z_][A-Za-z_]*)*\(?")
NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?")


def _secret_value(value: str) -> bool:
    # A key already redacted by shape: the value stops before its "]", and
    # redacting it again gave OPENAI_API_KEY=[REDACTED]].
    if value.startswith(MARK[:-1]) or len(value) < 6:
        return False
    if NUMBER.fullmatch(value) or CODE_LIKE.fullmatch(value):
        return False
    # Environment lookups and template placeholders name a secret, not hold it.
    if value.startswith(("$", "{{", "os.", "process.env", "<")):
        return False
    return True


def _assignment(match: re.Match) -> str:
    quote = match.group("quote") or ""
    value = match.group("qvalue") if quote else match.group("value")
    # A quoted value may hold spaces ("password": "my secret phrase"): the
    # whole of it goes, not just the first word.
    if not _secret_value(value):
        return match.group(0)
    return f"{match.group('name')}{match.group('sep')}{quote}{MARK}"


def redact_secrets(text):
    """The text with secrets replaced by [REDACTED]."""
    if not isinstance(text, str) or not text:
        return text
    for pattern in TOKENS:
        text = pattern.sub(MARK, text)
    text = BEARER.sub(lambda m: f"{m.group(1)}{m.group(2)}{MARK}", text)
    return ASSIGNMENT.sub(_assignment, text)


def redact_secrets_value(value):
    """Every string inside a value (dicts, lists): messages, tool calls and
    their arguments, a stored lesson or scene. Keys stay as they are."""
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, list):
        return [redact_secrets_value(v) for v in value]
    if isinstance(value, dict):
        return {k: redact_secrets_value(v) for k, v in value.items()}
    return value
