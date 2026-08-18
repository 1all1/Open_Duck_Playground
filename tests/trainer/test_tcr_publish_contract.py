import re
from pathlib import Path

SCRIPT = Path(__file__).parents[2] / "scripts" / "push-tcr.ps1"


def test_publish_script_forbids_latest_and_requires_digest_verification():
    text = SCRIPT.read_text(encoding="utf-8")
    assert '"latest"' not in text
    assert ":latest" not in text
    assert "--password-stdin" in text
    assert "docker buildx imagetools inspect" in text
    assert "docker pull" in text
    assert "RepoDigests" in text
    assert "tcr-training-release.json" in text


def test_publish_script_requires_immutable_source_arguments_and_digest_reference():
    text = SCRIPT.read_text(encoding="utf-8")
    for name in (
        "Registry",
        "Namespace",
        "Repository",
        "SourceCommit",
        "Image",
        "EvidenceDir",
    ):
        assert re.search(rf"\[Parameter\(Mandatory\)\].*\[string\]\${name}", text)
    assert "ValidatePattern('^[0-9a-f]{40}$')" in text
    assert "$Registry/$Namespace/$Repository:$SourceCommit" in text
    assert re.search(r"\^\[a-z0-9\.:-\]\+/\[a-z0-9\._/-\]\+@sha256", text)
