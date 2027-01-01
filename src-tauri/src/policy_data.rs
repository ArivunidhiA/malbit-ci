//! Shared managed-policy data schema. Loading and enforcement remain in policy.

use std::path::PathBuf;

fn default_recording_enabled() -> bool {
    true
}

fn present_option<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}

fn nonempty_string<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = <String as serde::Deserialize>::deserialize(deserializer)?;
    if value.is_empty() {
        return Err(serde::de::Error::custom("value cannot be empty"));
    }
    Ok(value)
}

#[derive(Clone, Debug, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ManagedGlossary {
    #[serde(deserialize_with = "nonempty_string")]
    pub(crate) authority_id: String,
    #[serde(deserialize_with = "nonempty_string")]
    pub(crate) key_id: String,
    pub(crate) ed25519_public_key: String,
    pub(crate) minimum_revision: u64,
}

#[derive(Clone, Debug, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ManagedPolicy {
    #[serde(default, rename = "$schema", deserialize_with = "present_option")]
    pub(crate) schema: Option<String>,
    #[serde(default)]
    pub(crate) disable_updater: bool,
    #[serde(default)]
    pub(crate) disable_model_downloads: bool,
    #[serde(default)]
    pub(crate) disable_diagnostics_export: bool,
    #[serde(default)]
    pub(crate) require_content_encryption: bool,
    /// R-24: refuse to run at all unless every runtime component comes from
    /// inside the application bundle. Off by default so a developer's
    /// checkout-backed install keeps working; an organization that actually
    /// deploys this app turns it on and the dev path stops being reachable.
    #[serde(default)]
    pub(crate) require_immutable_runtime: bool,
    #[serde(default = "default_recording_enabled")]
    pub(crate) recording_enabled: bool,
    #[serde(default, deserialize_with = "present_option")]
    pub(crate) shared_model_root: Option<PathBuf>,
    #[serde(default, deserialize_with = "present_option")]
    pub(crate) managed_recordings_root: Option<PathBuf>,
    #[serde(default, deserialize_with = "present_option")]
    pub(crate) managed_glossary: Option<ManagedGlossary>,
}

impl Default for ManagedPolicy {
    fn default() -> Self {
        Self {
            schema: None,
            disable_updater: false,
            disable_model_downloads: false,
            disable_diagnostics_export: false,
            require_content_encryption: false,
            require_immutable_runtime: false,
            recording_enabled: true,
            shared_model_root: None,
            managed_recordings_root: None,
            managed_glossary: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_shared_contract_examples() {
        let cases: serde_json::Value =
            serde_json::from_str(include_str!("../../sidecar/policy.contract.json")).unwrap();
        for case in cases.as_array().unwrap() {
            let result = serde_json::from_value::<ManagedPolicy>(case["policy"].clone());
            assert_eq!(
                result.is_ok(),
                case["accepted"].as_bool().unwrap(),
                "{}: {:?}",
                case["name"],
                result
            );
        }
    }

    #[test]
    fn policy_keys_match_canonical_schema() {
        let schema: serde_json::Value =
            serde_json::from_str(include_str!("../../sidecar/policy.schema.json")).unwrap();
        let serialized = serde_json::to_value(ManagedPolicy::default()).unwrap();
        assert_eq!(
            serialized.as_object().unwrap().keys().collect::<Vec<_>>(),
            schema["properties"]
                .as_object()
                .unwrap()
                .keys()
                .collect::<Vec<_>>()
        );
    }
}
