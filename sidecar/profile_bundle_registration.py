"""Closed dual-policy registration derived exclusively from signed authorities.

The registration is metadata, never a signature, key, path or runtime grant.
Historical v2-only bundles remain v2-only. New paired bundles use this exact
additional resource with both existing registered signature domains.
"""
if __package__:
    from .release_artifact_authority import (AuthorityError, VerifiedReleaseAuthority,
        canonical_json_sha256)
else:
    from release_artifact_authority import (AuthorityError, VerifiedReleaseAuthority,
        canonical_json_sha256)

REGISTRATION_NAME = "release-profile-bundle.v1.json"
REGISTRATION_RELATIVE = "profiles/" + REGISTRATION_NAME


def profile_bundle_registration(primary, failover):
    if (not isinstance(primary, VerifiedReleaseAuthority)
            or not isinstance(failover, VerifiedReleaseAuthority)
            or primary.get("staged_profile_policy_version") is not None
            or failover.get("staged_profile_policy_version") != 3
            or primary.get("platform") != "macos-arm64"
            or failover.get("platform") != "macos-arm64"):
        raise AuthorityError("dual registration requires verified macOS v2/v3 authorities")
    for field in ("release_identity", "model_release", "model_manifest_canonical_sha256",
                  "model_key_fingerprint", "profile_key_fingerprint"):
        if primary[field] != failover[field]:
            raise AuthorityError("dual registration authorities disagree: " + field)
    left, right = primary["profile_document"], failover["profile_document"]
    for field in ("selection_policy", "model_manifests"):
        if left[field] != right[field]:
            raise AuthorityError("dual registration policies disagree: " + field)
    # Every ordinary primary selection retains precisely its signed v2 row.
    for identifier, profile in primary["profiles"].items():
        if failover["profiles"].get(identifier) != profile:
            raise AuthorityError("v3 must preserve every registered v2 primary profile")
    edges = right["asr_failover"]
    if not edges or any(edge["platform"] != "macos-arm64"
                        or edge["primary_profile_id"] not in primary["profiles"]
                        or edge["fallback_profile_id"] in primary["profiles"] for edge in edges):
        raise AuthorityError("dual registration requires explicit v2-primary/new-backup edges")
    registered = set(primary["profiles"]) | {edge["fallback_profile_id"] for edge in edges}
    if set(failover["profiles"]) != registered:
        raise AuthorityError("v3 contains an unregistered extra profile")
    return {
        "schema_version": 1,
        "release_identity": dict(primary["release_identity"]),
        "platform": "macos-arm64",
        "model_release": primary["model_release"],
        "model_manifest_canonical_sha256": primary["model_manifest_canonical_sha256"],
        "profiles": {
            "primary_v2": {"policy_version": 2, "signature_domain": "raw-document-v2",
                "document": "profiles/model-profiles.v2.json",
                "signature": "profiles/model-profiles.v2.sig",
                "canonical_sha256": primary["profile_policy_canonical_sha256"]},
            "failover_v3": {"policy_version": 3, "signature_domain": "MALBIT-PROFILE-POLICY-V3\\0",
                "document": "profiles/model-profiles.v3.json",
                "signature": "profiles/model-profiles.v3.sig",
                "canonical_sha256": failover["profile_policy_canonical_sha256"]},
        },
    }


def validate_profile_bundle_registration(registration, primary, failover):
    expected = profile_bundle_registration(primary, failover)
    # Canonical equality rejects unknown/missing nested keys and bool-as-int.
    if canonical_json_sha256(registration) != canonical_json_sha256(expected):
        raise AuthorityError("dual profile registration differs from fresh signed authorities")
