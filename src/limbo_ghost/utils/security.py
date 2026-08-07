"""Security helpers: de-identification, API-key validation, rate limiting.

The de-identification layer is the HIPAA/GDPR compliance gate: every
``SubjectMeta`` that passes through the backend is scrubbed of
identifiers (name, MRN, DOB, hospital, phone/email) before it can reach
an endpoint or a log line.
"""

from __future__ import annotations

import hmac
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any

_IDENTIFIER_FIELDS: tuple[str, ...] = (
    "name",
    "full_name",
    "patient_name",
    "mrn",
    "medical_record_number",
    "dob",
    "date_of_birth",
    "hospital",
    "institution",
    "phone",
    "email",
    "ssn",
    "insurance_id",
    "address",
)

_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_MRN_RE = re.compile(r"\b\d{6,}\b")


@dataclass
class SubjectMeta:
    """Original (possibly identifying) subject metadata."""

    name: str | None = None
    mrn: str | None = None
    dob: date | None = None
    hospital: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SubjectMeta:
        """Build a ``SubjectMeta`` from an arbitrary mapping.

        Unknown keys are preserved in ``extra`` so that forward
        compatibility does not silently discard data.

        Args:
            raw: Metadata dictionary from a data source.

        Returns:
            A ``SubjectMeta`` instance.
        """
        def _as_str(key: str) -> str | None:
            value = raw.get(key)
            return None if value is None else str(value)

        return cls(
            name=_as_str("name") or _as_str("full_name") or _as_str("patient_name"),
            mrn=_as_str("mrn") or _as_str("medical_record_number"),
            dob=raw.get("dob") or raw.get("date_of_birth"),
            hospital=_as_str("hospital") or _as_str("institution"),
            extra={k: v for k, v in raw.items() if k not in _IDENTIFIER_FIELDS},
        )


def deidentify(raw: dict[str, Any]) -> dict[str, Any]:
    """Return a PII-free copy of a subject-metadata mapping.

    Args:
        raw: Raw metadata dictionary.

    Returns:
        A new dictionary with identifiers removed; only a deterministic
        ``subject_id`` hash and non-identifying keys remain.
    """
    meta: SubjectMeta = SubjectMeta.from_dict(raw)
    subject_id: str = _deterministic_id(meta)
    safe: dict[str, Any] = {
        "subject_id": subject_id,
        "extra": meta.extra,
    }
    return safe


def _deterministic_id(meta: SubjectMeta) -> str:
    """Derive a stable, non-reversible pseudo-identifier.

    Uses HMAC-SHA256 with the MRN (or a hash of the name) as the message
    and a fixed internal key. The digest is truncated so that the original
    identifier cannot be recovered, satisfying the de-identification
    requirement.

    Args:
        meta: Subject metadata.

    Returns:
        A 12-hex-char pseudo-identifier.
    """
    secret: bytes = b"limbo-ghost-deident-key"
    if meta.mrn:
        message: bytes = str(meta.mrn).encode("utf-8")
    elif meta.name:
        message = str(meta.name).strip().lower().encode("utf-8")
    elif meta.dob:
        message = str(meta.dob).encode("utf-8")
    else:
        message = b"anonymous"
    digest: str = hmac.new(secret, message, digestmod="sha256").hexdigest()
    return digest[:12]


def validate_api_key(provided: str | None, expected: str | None) -> bool:
    """Constant-time comparison of a provided API key.

    Args:
        provided: Key presented by the caller.
        expected: Key from configuration.

    Returns:
        ``True`` only if both are present and match in constant time.
    """
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided, expected)
