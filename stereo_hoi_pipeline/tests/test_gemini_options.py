"""Gemini options: billing project, media resolution, token usage (no network calls)."""

import pytest
import yaml
from google.auth.credentials import AnonymousCredentials

from video_pipeline.core.config import find_project_root
from video_pipeline.core.ego_config import load_ego_configuration
from video_pipeline.core.errors import ConfigError, InferenceError
from video_pipeline.inference.ego_labeller import _usage, build_provider
from video_pipeline.inference.gemini_client import GeminiProvider

INFERENCE = {"timeout_seconds": 10, "max_retries": 0, "retry_backoff_seconds": 1, "max_output_tokens": 256}


def _provider(spec, gcp_project="storage-project"):
    return build_provider({"provider": "gemini", "model": "m", "location": "asia-south1", **spec},
                          inference=INFERENCE, environment={}, gcp_project=gcp_project,
                          credentials_factory=AnonymousCredentials)


def test_flashlite_config_file_is_valid():
    root = find_project_root()
    cfg = load_ego_configuration(root, root / "configs" / "ego_qa_flashlite.yaml")
    spec = cfg.get("models")["gemini"]
    assert spec["model"] == "gemini-3.5-flash-lite" and spec["media_resolution"] == "low"
    assert spec["location"] == "asia-south1"


def test_project_and_media_resolution():
    default = _provider({}).describe()
    assert default["project"] == "storage-project" and "media_resolution" not in default
    described = _provider({"project": "billing-project", "media_resolution": "low"}).describe()
    assert described["project"] == "billing-project" and described["media_resolution"] == "low"
    # the label cache fingerprint changes with the resolution, so cached answers are not mixed up
    assert _provider({"media_resolution": "medium"}).describe() != _provider({"media_resolution": "low"}).describe()


def test_unknown_media_resolution():
    with pytest.raises(InferenceError, match="media_resolution"):
        GeminiProvider(project="p", location="l", model="m", credentials=AnonymousCredentials(), timeout_seconds=1,
                       max_retries=0, retry_backoff_seconds=1, max_output_tokens=None, media_resolution="ultra")


def test_config_rejects_bad_media_resolution(tmp_path):
    data = {"models": {"g": {"provider": "gemini", "model": "m", "location": "l", "media_resolution": "ultra",
                             "provides": ["hands", "activity", "content"]}},
            "content": {"enabled": True}, "cropping": {"min_models_per_decision": 1}}
    path = tmp_path / "user.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ConfigError, match="media_resolution"):
        load_ego_configuration(find_project_root(), path)


def test_usage_from_response():
    raw = {"usage_metadata": {"prompt_token_count": 274, "candidates_token_count": 5, "total_token_count": 279}}
    assert _usage(raw) == {"usage": {"prompt_token_count": 274, "candidates_token_count": 5,
                                     "thoughts_token_count": 0}}
    assert _usage({}) == {} and _usage(None) == {}
