// Shared by the real sidecar launcher and the proposed native input owner.
// This list is launch DATA, never a capability or a USER proof.
pub const SIDECAR_ENVIRONMENT_NAMES: &[&str] = &[
    "SystemRoot", "MALBIT_STARTUP_CONTEXT",
    "MALBIT_APPLICATION_SUPPORT_DIR",
    "MALBIT_WHISPER_CPP_ENDPOINT",
    "MALBIT_PRODUCTION", "NO_PROXY", "no_proxy", "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE", "OLLAMA_NO_CLOUD",
];
