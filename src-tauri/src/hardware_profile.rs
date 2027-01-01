//! Deterministic local hardware fit. Model bytes retain their signed runtime checks.

use serde_json::{json, Value};

const GIB: u64 = 1024 * 1024 * 1024;

struct Tier {
    id: &'static str,
    artifact: &'static str,
    name: &'static str,
    minimum_memory: u64,
    minimum_cores: usize,
    runtime_artifact: &'static str,
}

/// Highest tier first. Windows minimums and helper names are the signed Windows
/// profile/manifest template values; every other platform keeps its prior output.
fn tiers(windows: bool) -> [Tier; 2] {
    if windows {
        [
            Tier {
                id: "authority-8b-v1",
                artifact: "qwen3-8b-ollama",
                name: "qwen3:8b",
                minimum_memory: 32 * GIB,
                minimum_cores: 8,
                runtime_artifact: "whisper-server-windows-cuda-x64",
            },
            Tier {
                id: "balanced-4b-v1",
                artifact: "qwen3-4b-ollama",
                name: "qwen3:4b-instruct",
                minimum_memory: 16 * GIB,
                minimum_cores: 4,
                runtime_artifact: "whisper-server-windows-auto-x64",
            },
        ]
    } else {
        [
            Tier {
                id: "authority-8b-v1",
                artifact: "qwen3-8b-ollama",
                name: "qwen3:8b",
                minimum_memory: 18 * GIB,
                minimum_cores: 8,
                runtime_artifact: "whisper-server-windows-cpu-x64",
            },
            Tier {
                id: "balanced-4b-v1",
                artifact: "qwen3-4b-ollama",
                name: "qwen3:4b",
                minimum_memory: 16 * GIB,
                minimum_cores: 4,
                runtime_artifact: "whisper-server-windows-cpu-x64",
            },
        ]
    }
}

pub(crate) fn device_profile_status() -> Value {
    device_profile_with(
        &crate::platform::compute::NativeCompute,
        cfg!(target_os = "windows"),
    )
}

fn device_profile_with(
    compute: &impl crate::platform::compute::PlatformCompute,
    windows: bool,
) -> Value {
    let resources = compute.host_resources();
    hardware_profile(resources.memory_bytes, resources.cpu_cores, windows)
}

/// Tiers only rank models: the largest tier that fits wins, and a host that
/// fits none still gets the smallest tier. Hardware never blocks a launch.
fn hardware_profile(memory_bytes: u64, cpu_cores: usize, windows: bool) -> Value {
    let tiers = tiers(windows);
    let tier = tiers
        .iter()
        .find(|tier| memory_bytes >= tier.minimum_memory && cpu_cores >= tier.minimum_cores)
        .unwrap_or_else(|| tiers.last().expect("at least one tier"));
    let selection = json!({
        "valid": true,
        "selected": tier.id,
        "models": {
            "asr": {"artifact_id": "whisper-large-v3-turbo", "name": "whisper-large-v3-turbo"},
            "translation": {"artifact_id": tier.artifact, "name": tier.name}
        },
        "runtime": {
            "translation_runtime": "ollama",
            "runtime_artifact": tier.runtime_artifact,
            "draft_policy": "finals_only"
        }
    });
    json!({
        "valid": selection["valid"],
        "capabilities": {"memory_bytes": memory_bytes, "cpu_cores": cpu_cores},
        "selection": selection,
        "candidate_selection": selection
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct SyntheticCompute(u64, usize);
    impl crate::platform::compute::PlatformCompute for SyntheticCompute {
        fn host_resources(&self) -> crate::platform::compute::HostResources {
            crate::platform::compute::HostResources {
                memory_bytes: self.0,
                cpu_cores: self.1,
            }
        }
    }

    #[test]
    fn platform_compute_observation_preserves_policy_and_capability_output() {
        let status = device_profile_with(&SyntheticCompute(16 * 1024 * 1024 * 1024, 4), false);
        assert_eq!(status["valid"], true);
        assert_eq!(
            status["capabilities"],
            json!({
                "memory_bytes": 17179869184_u64, "cpu_cores": 4
            })
        );
        assert_eq!(
            status["selection"],
            json!({
                "valid": true,
                "selected": "balanced-4b-v1",
                "models": {
                    "asr": {"artifact_id": "whisper-large-v3-turbo", "name": "whisper-large-v3-turbo"},
                    "translation": {"artifact_id": "qwen3-4b-ollama", "name": "qwen3:4b"}
                },
                "runtime": {
                    "translation_runtime": "ollama",
                    "runtime_artifact": "whisper-server-windows-cpu-x64",
                    "draft_policy": "finals_only"
                }
            })
        );
        assert_eq!(status["candidate_selection"], status["selection"]);
    }

    #[test]
    fn hardware_tiers_cover_memory_and_cpu_boundaries() {
        let gib = 1024 * 1024 * 1024;
        for (memory, cores, selected) in [
            (18 * gib, 8, Some("authority-8b-v1")),
            (18 * gib - 1, 8, Some("balanced-4b-v1")),
            (18 * gib, 7, Some("balanced-4b-v1")),
            (16 * gib, 4, Some("balanced-4b-v1")),
            (16 * gib - 1, 4, Some("balanced-4b-v1")),
            (32 * gib, 3, Some("balanced-4b-v1")),
            (8 * gib, 2, Some("balanced-4b-v1")),
            (0, 0, Some("balanced-4b-v1")),
        ] {
            let status = device_profile_with(&SyntheticCompute(memory, cores), false);
            assert_eq!(status["selection"]["selected"].as_str(), selected);
            assert_eq!(status["selection"]["valid"], true);
            assert_eq!(status["valid"], true);
            assert_eq!(status["capabilities"]["memory_bytes"], memory);
        }
    }

    #[test]
    fn selected_tier_carries_the_model_tuple_used_by_existing_callers() {
        let status = device_profile_with(&SyntheticCompute(18 * 1024 * 1024 * 1024, 8), false);
        assert_eq!(
            crate::policy::selected_profile_id(&status).as_deref(),
            Some("authority-8b-v1")
        );
        assert_eq!(
            crate::policy::selected_profile_artifact(&status, "asr").as_deref(),
            Some("whisper-large-v3-turbo")
        );
        assert_eq!(
            crate::policy::selected_profile_artifact(&status, "translation").as_deref(),
            Some("qwen3-8b-ollama")
        );
    }

    const LAPTOP_BYTES: u64 = 16_849_264_640;

    fn selected(windows: bool, memory: u64, cores: usize) -> Option<String> {
        device_profile_with(&SyntheticCompute(memory, cores), windows)["selection"]
            ["selected"]
            .as_str()
            .map(str::to_string)
    }

    #[test]
    fn every_windows_runtime_artifact_exists_in_the_windows_manifest_template() {
        let manifest: Value = serde_json::from_str(include_str!(
            "../../packaging/model-manifest.windows-x86_64.v2.template.json"
        ))
        .unwrap();
        let helpers: Vec<&str> = manifest["artifacts"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|row| row["kind"] == "runtime-helper")
            .map(|row| row["id"].as_str().unwrap())
            .collect();
        for tier in tiers(true) {
            assert!(
                helpers.contains(&tier.runtime_artifact),
                "{} names {} which the Windows manifest template lacks",
                tier.id,
                tier.runtime_artifact
            );
        }
    }

    #[test]
    fn windows_tiers_match_the_signed_windows_profile_template() {
        let profiles: Value = serde_json::from_str(include_str!(
            "../../packaging/model-profiles.v2.template.json"
        ))
        .unwrap();
        for tier in tiers(true) {
            let profile = profiles["profiles"]
                .as_array()
                .unwrap()
                .iter()
                .find(|row| row["id"] == tier.id)
                .unwrap();
            let windows = &profile["platforms"]["windows-x86_64"];
            assert_eq!(windows["minimum_memory_bytes"], tier.minimum_memory, "{}", tier.id);
            assert_eq!(windows["runtime_artifact"], tier.runtime_artifact, "{}", tier.id);
            assert_eq!(profile["models"]["translation"]["artifact_id"], tier.artifact);
        }
    }

    #[test]
    fn windows_eight_b_needs_the_signed_32_gib_and_four_b_needs_16_gib() {
        let gib = GIB;
        assert_eq!(selected(true, 18 * gib, 8).as_deref(), Some("balanced-4b-v1"));
        assert_eq!(selected(true, 32 * gib - 1, 8).as_deref(), Some("balanced-4b-v1"));
        assert_eq!(selected(true, 32 * gib, 8).as_deref(), Some("authority-8b-v1"));
        let status = device_profile_with(&SyntheticCompute(16 * gib, 8), true);
        assert_eq!(
            status["selection"]["runtime"]["runtime_artifact"],
            "whisper-server-windows-auto-x64"
        );
        let status = device_profile_with(&SyntheticCompute(32 * gib, 8), true);
        assert_eq!(
            status["selection"]["runtime"]["runtime_artifact"],
            "whisper-server-windows-cuda-x64"
        );
    }

    #[test]
    fn windows_4b_selects_the_instruct_model_and_macos_keeps_the_base_tag() {
        // qwen3:4b keeps emitting reasoning with think:false on Windows (measured).
        let gib = GIB;
        let windows = device_profile_with(&SyntheticCompute(16 * gib, 8), true);
        assert_eq!(windows["selection"]["selected"], "balanced-4b-v1");
        assert_eq!(
            windows["selection"]["models"]["translation"],
            json!({"artifact_id": "qwen3-4b-ollama", "name": "qwen3:4b-instruct"})
        );
        let mac = device_profile_with(&SyntheticCompute(16 * gib, 8), false);
        assert_eq!(mac["selection"]["models"]["translation"]["name"], "qwen3:4b");
        // The Windows manifest names the same runtime model the selector reports.
        let manifest: Value = serde_json::from_str(include_str!(
            "../../packaging/model-manifest.windows-x86_64.v2.template.json"
        ))
        .unwrap();
        let row = manifest["artifacts"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["id"] == "qwen3-4b-ollama")
            .unwrap();
        assert_eq!(row["runtime_name"], "qwen3:4b-instruct");
    }

    #[test]
    fn a_small_machine_still_gets_the_smallest_profile_and_models() {
        let gib = GIB;
        for windows in [false, true] {
            // 8 GB / 2 cores, the owner's 15.69 GiB laptop, and a zero reading.
            for (memory, cores) in [(8 * gib, 2), (LAPTOP_BYTES, 8), (0, 0)] {
                let status = device_profile_with(&SyntheticCompute(memory, cores), windows);
                assert_eq!(status["valid"], true);
                assert_eq!(
                    crate::policy::selected_profile_id(&status).as_deref(),
                    Some("balanced-4b-v1")
                );
                assert_eq!(
                    crate::policy::selected_profile_artifact(&status, "asr").as_deref(),
                    Some("whisper-large-v3-turbo")
                );
                assert_eq!(
                    crate::policy::selected_profile_artifact(&status, "translation").as_deref(),
                    Some("qwen3-4b-ollama")
                );
                assert!(crate::policy::production_profile_ready(&status));
            }
        }
    }

    #[test]
    fn macos_output_is_unchanged_by_the_windows_tiers() {
        let status = device_profile_with(&SyntheticCompute(18 * GIB, 8), false);
        assert_eq!(status["selection"]["selected"], "authority-8b-v1");
        assert_eq!(
            status["selection"]["runtime"]["runtime_artifact"],
            "whisper-server-windows-cpu-x64"
        );
        assert_eq!(selected(false, LAPTOP_BYTES, 8).as_deref(), Some("balanced-4b-v1"));
        assert_eq!(selected(false, 16 * GIB, 8).as_deref(), Some("balanced-4b-v1"));
    }
}
