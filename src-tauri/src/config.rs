//! Shared user settings, validated against the same schema as the sidecar and HUD.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::sync::OnceLock;

const SCHEMA_JSON: &str = include_str!("../../sidecar/malbit-config.schema.json");

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct MalbitConfig {
    pub data_dir: Option<String>,
    pub source_lang: String,
    pub target_lang: String,
    pub compute_backend: String,
    pub asr_model: Option<String>,
    pub llm_model: String,
    pub llm_backend: String,
    pub vad_sensitivity: f64,
    pub aec_enabled: bool,
    pub diarization_enabled: bool,
    pub include_my_voice: bool,
    pub hud_opacity: f64,
    pub auto_detect_meetings: bool,
    pub glossary_path: Option<String>,
    pub debug_telemetry: bool,
    pub hardware_profile: String,
}

#[derive(Deserialize)]
struct BundledSchema {
    properties: BTreeMap<String, PropertyRule>,
}

#[derive(Deserialize)]
struct PropertyRule {
    #[serde(rename = "type", default)]
    value_type: Value,
    #[serde(flatten)]
    constraints: Map<String, Value>,
}

impl PropertyRule {
    fn default_value(&self) -> Value {
        self.constraints
            .get("default")
            .cloned()
            .unwrap_or(Value::Null)
    }
}

fn properties() -> &'static BTreeMap<String, PropertyRule> {
    static SCHEMA: OnceLock<BundledSchema> = OnceLock::new();
    &SCHEMA
        .get_or_init(|| serde_json::from_str(SCHEMA_JSON).expect("valid bundled config schema"))
        .properties
}

pub(crate) fn defaults() -> Map<String, Value> {
    properties()
        .iter()
        .map(|(key, rule)| (key.clone(), rule.default_value()))
        .collect()
}

fn validate_setting(key: &str, value: &Value) -> Result<(), String> {
    let rule = properties()
        .get(key)
        .ok_or_else(|| format!("unknown sidecar config key: {key}"))?;
    let matches_type = |kind: &str| match kind {
        "null" => value.is_null(),
        "string" => value.is_string(),
        "boolean" => value.is_boolean(),
        "number" => value.is_number(),
        "integer" => value.as_i64().is_some() || value.as_u64().is_some(),
        _ => false,
    };
    let type_valid = match &rule.value_type {
        Value::String(kind) => matches_type(kind),
        Value::Array(kinds) => kinds.iter().filter_map(Value::as_str).any(matches_type),
        _ => false,
    };
    if !type_valid {
        return Err(format!("invalid type for config setting {key}"));
    }
    let rule = &rule.constraints;
    if let Some(choices) = rule.get("enum").and_then(Value::as_array) {
        if !choices.contains(value) {
            return Err(format!("unsupported value for config setting {key}"));
        }
    }
    if let Some(number) = value.as_f64() {
        if !number.is_finite()
            || rule
                .get("minimum")
                .and_then(Value::as_f64)
                .is_some_and(|min| number < min)
            || rule
                .get("maximum")
                .and_then(Value::as_f64)
                .is_some_and(|max| number > max)
        {
            return Err(format!("out-of-range config setting {key}"));
        }
    }
    if let Some(text) = value.as_str() {
        if rule
            .get("minLength")
            .and_then(Value::as_u64)
            .is_some_and(|min| text.chars().count() < min as usize)
            || rule
                .get("maxLength")
                .and_then(Value::as_u64)
                .is_some_and(|max| text.chars().count() > max as usize)
        {
            return Err(format!("invalid length for config setting {key}"));
        }
    }
    Ok(())
}

pub(crate) fn validate_patch(raw: &str) -> Result<Map<String, Value>, String> {
    let value: Value =
        serde_json::from_str(raw).map_err(|error| format!("invalid JSON: {error}"))?;
    let object = value
        .as_object()
        .ok_or_else(|| "config must be a JSON object".to_string())?;
    for (key, value) in object {
        validate_setting(key, value)?;
    }
    Ok(object.clone())
}

/// Old user preferences are read once through their equivalent typed field.
/// Launcher-owned paths, tokens and policy never become renderer settings.
pub(crate) fn from_value(value: &Value) -> Result<MalbitConfig, String> {
    let object = value
        .as_object()
        .ok_or_else(|| "config must be a JSON object".to_string())?;
    let mut settings = defaults();
    for (legacy, key) in [
        ("MALBIT_TRANSLATION_MODEL", "llm_model"),
        ("MALBIT_PRIMARY_LANG", "source_lang"),
        ("MALBIT_GLOSSARY_OVERRIDE_DIR", "glossary_path"),
    ] {
        if let Some(value @ Value::String(_)) = object.get(legacy) {
            if validate_setting(key, value).is_ok() {
                settings.insert(key.into(), value.clone());
            }
        }
    }
    for (legacy, key, default_on) in [
        ("MALBIT_DIARIZE", "diarization_enabled", true),
        ("MALBIT_DEBUG", "debug_telemetry", false),
    ] {
        if let Some(Value::String(text)) = object.get(legacy) {
            settings.insert(
                key.into(),
                Value::Bool(if default_on { text != "0" } else { text == "1" }),
            );
        }
    }
    for legacy in ["MALBIT_ECHO_GATE", "MALBIT_MIC_VPIO"] {
        let enabled = match object.get(legacy) {
            Some(Value::Bool(value)) => Some(*value),
            Some(Value::String(value)) if value == "1" => Some(true),
            Some(Value::String(value)) if value == "0" => Some(false),
            _ => None,
        };
        if let Some(enabled) = enabled {
            settings.insert("aec_enabled".into(), Value::Bool(enabled));
            break;
        }
    }
    if let Some(number) = object
        .get("MALBIT_VAD_SILERO_THRESHOLD")
        .and_then(Value::as_str)
        .and_then(|text| text.parse::<f64>().ok())
        .filter(|number| number.is_finite())
    {
        settings.insert(
            "vad_sensitivity".into(),
            serde_json::json!((1.0 - number / 0.6).clamp(0.0, 1.0)),
        );
    }
    for (key, value) in object {
        if properties().contains_key(key) {
            validate_setting(key, value)?;
            settings.insert(key.clone(), value.clone());
        }
    }
    serde_json::from_value(Value::Object(settings))
        .map_err(|error| format!("invalid config: {error}"))
}

pub(crate) fn value(config: &MalbitConfig) -> Value {
    serde_json::to_value(config).expect("serializable config settings")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_rule_deserialization_preserves_missing_and_invalid_types() {
        let missing_default: PropertyRule = serde_json::from_str(r#"{"type":"string"}"#).unwrap();
        assert_eq!(missing_default.default_value(), Value::Null);
        for (raw, expected) in [
            (r#"{"default":true,"minimum":0}"#, Value::Null),
            (r#"{"type":null,"default":true,"minimum":0}"#, Value::Null),
            (r#"{"type":7,"default":true,"minimum":0}"#, Value::from(7)),
        ] {
            let rule: PropertyRule = serde_json::from_str(raw).unwrap();
            assert_eq!(rule.value_type, expected);
            assert_eq!(rule.constraints["default"], Value::Bool(true));
            assert_eq!(rule.constraints["minimum"], Value::from(0));
        }
        for malformed in [
            "null",
            "[]",
            r#"{"properties":null}"#,
            r#"{"properties":[]}"#,
        ] {
            assert!(serde_json::from_str::<BundledSchema>(malformed).is_err());
        }
    }

    #[test]
    fn schema_defaults_form_the_complete_typed_document() {
        let config = from_value(&serde_json::json!({})).unwrap();
        let actual = value(&config);
        assert_eq!(actual.as_object().unwrap().len(), 16);
        assert_eq!(actual, Value::Object(defaults()));
        assert!(config.include_my_voice);
        assert_eq!(config.hud_opacity, 0.9);
        assert!(config.asr_model.is_none());
    }

    #[test]
    fn typed_fields_override_legacy_preferences() {
        let config = from_value(&serde_json::json!({
            "MALBIT_DIARIZE": "0",
            "MALBIT_DEBUG": "1",
            "MALBIT_TRANSLATION_MODEL": "legacy:model",
            "MALBIT_VAD_SILERO_THRESHOLD": "0.3",
            "llm_model": "current:model",
            "debug_telemetry": false,
        }))
        .unwrap();
        assert!(!config.diarization_enabled);
        assert!(!config.debug_telemetry);
        assert_eq!(config.llm_model, "current:model");
        assert_eq!(config.vad_sensitivity, 0.5);
    }

    #[test]
    fn legacy_echo_preferences_migrate_with_typed_values_taking_precedence() {
        for (raw, expected) in [
            (
                serde_json::json!({"MALBIT_ECHO_GATE": "0", "MALBIT_MIC_VPIO": "1"}),
                false,
            ),
            (
                serde_json::json!({"MALBIT_ECHO_GATE": "invalid", "MALBIT_MIC_VPIO": "0"}),
                false,
            ),
            (serde_json::json!({"MALBIT_MIC_VPIO": true}), true),
            (
                serde_json::json!({"MALBIT_ECHO_GATE": "0", "aec_enabled": true}),
                true,
            ),
        ] {
            assert_eq!(from_value(&raw).unwrap().aec_enabled, expected);
        }
    }

    #[test]
    fn patches_reject_unknown_fields_and_invalid_types_before_persistence() {
        for payload in [
            r#"[]"#,
            r#"{"unknown":true}"#,
            r#"{"debug_telemetry":1}"#,
            r#"{"data_dir":""}"#,
            r#"{"asr_model":false}"#,
            r#"{"hardware_profile":"fictional"}"#,
            r#"{"vad_sensitivity":1.01}"#,
        ] {
            assert!(validate_patch(payload).is_err(), "{payload}");
        }
        assert!(validate_patch(r#"{"data_dir":null,"asr_model":"local-model"}"#).is_ok());
    }
}
