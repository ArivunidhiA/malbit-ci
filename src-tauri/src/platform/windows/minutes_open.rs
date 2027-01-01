//! Windows ordinary-session receipts. Candidate/sparse authority stays refused.
use super::{decode_core_authority_json, digest, require, Refused, Result, MIB};
use crate::paths::windows_data::verify_private;
use crate::platform::{
    close_manifest::open,
    held_handles::{open_input, HeldInput},
};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    io::{self, Read},
    path::{Path, PathBuf},
};
use windows::Win32::Storage::FileSystem::{
    FILE_LIST_DIRECTORY, FILE_READ_ATTRIBUTES, FILE_SHARE_READ, READ_CONTROL,
};

const INCOMPLETE: [&str; 6] = [
    ".minutes-extraction-publication.v1.json",
    "capture-sparse-v3.session",
    ".session-output-budget.lock",
    ".minutes-publication-v2",
    ".output-stage-claims.json",
    "ordinary-state.frames",
];

fn held(path: &Path) -> Result<HeldInput> {
    let input = open_input(path).ok_or(Refused)?;
    verify_private(&input.file).map_err(|_| Refused)?;
    Ok(input)
}

fn bounded(input: &HeldInput, limit: u64) -> Result<impl Read + '_> {
    let file = &input.file;
    let size = file.metadata().map_err(|_| Refused)?.len();
    require(size > 0 && size <= limit)?;
    Ok(file.take(limit + 1))
}

fn json(input: &HeldInput, limit: u64) -> Result<Value> {
    let mut bytes = Vec::new();
    bounded(input, limit)?
        .read_to_end(&mut bytes)
        .map_err(|_| Refused)?;
    require(bytes.len() as u64 <= limit)?;
    decode_core_authority_json(&bytes)
}

fn exact_hash(input: &HeldInput, limit: u64, expected: &Value) -> Result<()> {
    let expected = digest(expected)?;
    let mut hasher = Sha256::new();
    let read = io::copy(&mut bounded(input, limit)?, &mut hasher).map_err(|_| Refused)?;
    require(
        read == input.file.metadata().map_err(|_| Refused)?.len()
            && read <= limit
            && format!("{:x}", hasher.finalize()) == expected,
    )
}

fn reject_uncommitted(session: &Path, manifest: &HeldInput) -> Result<()> {
    require(
        INCOMPLETE
            .into_iter()
            .all(|name| manifest.sibling_absent(&session.join(name))),
    )
}

pub(super) fn with_verified<T>(
    base: &Path,
    session: &str,
    member: &str,
    opener: impl FnOnce(&Path) -> T,
) -> Result<T> {
    require(super::is_minutes_member(member))?;
    require(uuid::Uuid::parse_str(session).is_ok_and(|id| id.to_string() == session))?;
    let dir: PathBuf = base.join(session);
    let state = held(&dir.join("session.json"))?;
    let directory = open(
        &dir,
        FILE_LIST_DIRECTORY.0 | FILE_READ_ATTRIBUTES.0 | READ_CONTROL.0,
        FILE_SHARE_READ.0,
    )
    .map_err(|_| Refused)?;
    verify_private(&directory).map_err(|_| Refused)?;
    reject_uncommitted(&dir, &state)?;
    let metadata = json(&state, MIB)?;
    require(
        metadata["schema_version"] == 2
            && metadata["session_id"] == session
            && metadata["capture_authority_backend"] == "sqlite_hwm_v1"
            && metadata.get("capture_output_budget_policy").is_none()
            && matches!(
                metadata["lifecycle_state"].as_str(),
                Some("complete" | "complete_degraded")
            )
            && metadata["post_jobs"]["minutes"] == "complete",
    )?;

    let receipt = held(&dir.join("minutes.json"))?;
    let publication = json(&receipt, 4 * MIB)?;
    require(
        publication["status"] == "complete"
            && matches!(publication.get("partial"), None | Some(Value::Bool(false)))
            && publication["extraction_artifact"] == "minutes-extraction.v1.json",
    )?;
    let extraction = held(&dir.join("minutes-extraction.v1.json"))?;
    let mut raw = Vec::new();
    bounded(&extraction, 8 * MIB)?
        .read_to_end(&mut raw)
        .map_err(|_| Refused)?;
    require(
        raw.len() as u64 <= 8 * MIB
            && format!("{:x}", Sha256::digest(&raw))
                == digest(&publication["extraction_artifact_sha256"])?,
    )?;
    let document = decode_core_authority_json(&raw)?;
    require(
        document["schema"] == 1
            && document["session_id"] == session
            && document["created_at"] == metadata["created_at"]
            && document["created_at"]
                .as_str()
                .is_some_and(|value| !value.is_empty()),
    )?;
    let payloads: std::collections::BTreeMap<&str, &serde_json::value::RawValue> =
        serde_json::from_slice(&raw).map_err(|_| Refused)?;
    let payload = payloads.get("minutes").ok_or(Refused)?;
    require(
        document["minutes"].is_object()
            && format!("{:x}", Sha256::digest(payload.get().as_bytes()))
                == digest(&document["payload_sha256"])?,
    )?;
    let english = held(&dir.join("minutes.docx"))?;
    let bilingual = held(&dir.join("minutes-bilingual.docx"))?;
    exact_hash(&english, 64 * MIB, &publication["canonical_docx_sha256"])?;
    exact_hash(
        &bilingual,
        64 * MIB,
        &publication["canonical_bilingual_docx_sha256"],
    )?;
    for file in [
        &directory,
        &state.file,
        &receipt.file,
        &extraction.file,
        &english.file,
        &bilingual.file,
    ] {
        verify_private(file).map_err(|_| Refused)?;
    }
    reject_uncommitted(&dir, &state)?;
    // Proves the normal local path up to handover. The associated document app
    // controls how and when it consumes the pathname.
    Ok(opener(&dir.join(member)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::minutes_semantic_authority::{
        minutes_available_at, route_minutes_open_at, REFUSAL_CODE,
    };
    use serde_json::json;
    use std::fs;

    #[test]
    fn ordinary_committed_windows_minutes_dispatch_both_fixed_members_and_refuse_drift() {
        let base = std::env::temp_dir().join(format!("malbit-minutes-{}", uuid::Uuid::new_v4()));
        crate::paths::windows_data::prepare(&base).unwrap();
        let session = uuid::Uuid::new_v4().to_string();
        let dir = base.join(&session);
        fs::create_dir(&dir).unwrap();
        let state = json!({
            "schema_version": 2,
            "session_id": session,
            "capture_authority_backend": "sqlite_hwm_v1",
            "lifecycle_state": "complete_degraded",
            "post_jobs": {"minutes": "complete"},
            "created_at": "2026-12-20T18:00:00Z",
        });
        let state_path = dir.join("session.json");
        fs::write(&state_path, serde_json::to_vec(&state).unwrap()).unwrap();
        let english = b"public test English document bytes";
        let bilingual = b"public test bilingual document bytes";
        let payload = json!({
            "meeting_title": "Public fixture review",
            "meeting_title_ko": "공개 테스트 검토",
            "topics": [],
        });
        let extraction = json!({
            "schema": 1,
            "session_id": session,
            "created_at": state["created_at"],
            "minutes": payload,
            "payload_sha256": format!("{:x}", Sha256::digest(serde_json::to_vec(&payload).unwrap())),
        });
        let extraction = serde_json::to_vec(&extraction).unwrap();
        let receipt = json!({
            "status": "complete",
            "canonical_docx_sha256": format!("{:x}", Sha256::digest(english)),
            "canonical_bilingual_docx_sha256": format!("{:x}", Sha256::digest(bilingual)),
            "extraction_artifact": "minutes-extraction.v1.json",
            "extraction_artifact_sha256": format!("{:x}", Sha256::digest(&extraction)),
            "docx_path": "ignored-public-test-external.docx",
            "bilingual_docx_path": "ignored-public-test-bilingual-external.docx",
        });
        fs::write(dir.join("minutes-extraction.v1.json"), extraction).unwrap();
        fs::write(
            dir.join("minutes.json"),
            serde_json::to_vec(&receipt).unwrap(),
        )
        .unwrap();
        fs::write(dir.join("minutes.docx"), english).unwrap();
        fs::write(dir.join("minutes-bilingual.docx"), bilingual).unwrap();
        assert!(minutes_available_at(&base, &session));
        for member in ["minutes.docx", "minutes-bilingual.docx"] {
            assert_eq!(
                route_minutes_open_at(&base, &session, member, |path| Ok(path.to_owned())),
                Ok(dir.join(member))
            );
        }
        let assert_refusal = || {
            assert!(!minutes_available_at(&base, &session));
            for member in ["minutes.docx", "minutes-bilingual.docx"] {
                assert_eq!(
                    route_minutes_open_at(&base, &session, member, |_| {
                        panic!("unsafe open reached delegate");
                    }),
                    Err::<(), _>(REFUSAL_CODE.into())
                );
            }
        };

        let extraction_path = dir.join("minutes-extraction.v1.json");
        let original_extraction = fs::read(&extraction_path).unwrap();
        let mut stale_payload: Value = serde_json::from_slice(&original_extraction).unwrap();
        stale_payload["minutes"]["meeting_title"] = "Altered title".into();
        let stale_payload = serde_json::to_vec(&stale_payload).unwrap();
        let mut rebound_receipt = receipt.clone();
        rebound_receipt["extraction_artifact_sha256"] =
            format!("{:x}", Sha256::digest(&stale_payload)).into();
        fs::write(&extraction_path, &stale_payload).unwrap();
        fs::write(
            dir.join("minutes.json"),
            serde_json::to_vec(&rebound_receipt).unwrap(),
        )
        .unwrap();
        assert_refusal();
        fs::write(&extraction_path, original_extraction).unwrap();
        fs::write(
            dir.join("minutes.json"),
            serde_json::to_vec(&receipt).unwrap(),
        )
        .unwrap();

        fs::write(dir.join("minutes.docx"), b"altered").unwrap();
        assert_refusal();
        fs::write(dir.join("minutes.docx"), english).unwrap();
        fs::write(dir.join("minutes-bilingual.docx"), b"altered").unwrap();
        assert_refusal();
        fs::write(dir.join("minutes-bilingual.docx"), bilingual).unwrap();
        let receipt_path = dir.join("minutes.json");
        let mut draft = receipt.clone();
        draft["partial"] = true.into();
        fs::write(&receipt_path, serde_json::to_vec(&draft).unwrap()).unwrap();
        assert_refusal();
        let mut legacy = receipt.clone();
        legacy
            .as_object_mut()
            .unwrap()
            .remove("extraction_artifact");
        legacy
            .as_object_mut()
            .unwrap()
            .remove("extraction_artifact_sha256");
        fs::write(&receipt_path, serde_json::to_vec(&legacy).unwrap()).unwrap();
        assert_refusal();
        fs::write(&receipt_path, serde_json::to_vec(&receipt).unwrap()).unwrap();
        for name in [
            ".minutes-extraction-publication.v1.json",
            "capture-sparse-v3.session",
            "ordinary-state.frames",
        ] {
            fs::write(dir.join(name), b"present").unwrap();
            assert_refusal();
            fs::remove_file(dir.join(name)).unwrap();
        }
        let mut wrong_schema = state.clone();
        wrong_schema["schema_version"] = 3.into();
        fs::write(&state_path, serde_json::to_vec(&wrong_schema).unwrap()).unwrap();
        assert_refusal();
        let mut policy = state.clone();
        policy["capture_output_budget_policy"] = serde_json::json!({});
        fs::write(&state_path, serde_json::to_vec(&policy).unwrap()).unwrap();
        assert_refusal();
        let mut sparse = state;
        sparse["capture_authority_backend"] = "sparse_segmented_v3".into();
        fs::write(&state_path, serde_json::to_vec(&sparse).unwrap()).unwrap();
        assert_refusal();
        fs::remove_dir_all(base).unwrap();
    }
}
