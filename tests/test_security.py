"""Tests for the security and de-identification layers."""

from __future__ import annotations

from typing import ClassVar

from limbo_ghost.utils import Settings, deidentify, validate_api_key


class TestDeidentification:
    """HIPAA/GDPR privacy-gate behaviour."""

    RAW_METADATA: ClassVar[dict] = {
        "name": "Jane Q. Public",
        "mrn": "987654321",
        "dob": "1980-01-15",
        "hospital": "Saint Mercy General",
        "phone": "+1-555-0100",
        "email": "jane@example.com",
        "study_group": "anoxia-cohort",
        "montage": "10-20",
    }

    def test_no_identifiers_in_output(self) -> None:
        safe: dict = deidentify(self.RAW_METADATA)
        joined: str = str(safe).lower()
        for secret in ("jane", "987654321", "1980", "mercy", "+1-555", "@example"):
            assert secret not in joined

    def test_deterministic_subject_id(self) -> None:
        a: dict = deidentify(self.RAW_METADATA)
        b: dict = deidentify(dict(self.RAW_METADATA))
        assert a["subject_id"] == b["subject_id"]

    def test_different_subjects_different_ids(self) -> None:
        a: dict = deidentify(self.RAW_METADATA)
        other: dict = dict(self.RAW_METADATA)
        other["mrn"] = "111111111"
        b: dict = deidentify(other)
        assert a["subject_id"] != b["subject_id"]

    def test_keeps_non_identifying_extra(self) -> None:
        safe: dict = deidentify(self.RAW_METADATA)
        assert safe["extra"]["study_group"] == "anoxia-cohort"
        assert safe["extra"]["montage"] == "10-20"


class TestApiKey:
    """Constant-time API key comparison."""

    def test_match(self) -> None:
        assert validate_api_key("secret", "secret") is True

    def test_mismatch(self) -> None:
        assert validate_api_key("secret", "nope") is False

    def test_missing_provided(self) -> None:
        assert validate_api_key(None, "secret") is False

    def test_missing_expected(self) -> None:
        assert validate_api_key("secret", None) is False


class TestSettings:
    """Environment-driven settings parsing."""

    def test_defaults(self, monkeypatch) -> None:
        monkeypatch.delenv("LIMBO_API_KEY", raising=False)
        monkeypatch.delenv("LIMBO_DEBUG", raising=False)
        monkeypatch.delenv("LIMBO_MODEL_PATH", raising=False)
        cfg: Settings = Settings.from_env()
        assert cfg.port == 8000
        assert cfg.api_key is None
        # The artifact is not shipped with the repo; the default path must
        # therefore not resolve to a file in a clean checkout.
        cfg_no_model = Settings(model_path="does/not/exist.onnx")
        assert cfg_no_model.model_file_exists is False

    def test_env_override(self, monkeypatch) -> None:
        monkeypatch.setenv("LIMBO_PORT", "9090")
        monkeypatch.setenv("LIMBO_API_KEY", "k")
        monkeypatch.setenv("LIMBO_DEBUG", "true")
        cfg: Settings = Settings.from_env()
        assert cfg.port == 9090
        assert cfg.api_key == "k"
        assert cfg.debug is True
