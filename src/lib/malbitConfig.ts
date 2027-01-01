import schema from "../../sidecar/malbit-config.schema.json";

export interface MalbitConfig {
  data_dir: string | null;
  source_lang: "auto" | "ko" | "en";
  target_lang: "ko" | "en";
  compute_backend: "auto" | "mlx-whisper" | "whisper.cpp";
  asr_model: string | null;
  llm_model: string;
  llm_backend: "ollama" | "ct2";
  vad_sensitivity: number;
  aec_enabled: boolean;
  diarization_enabled: boolean;
  include_my_voice: boolean;
  hud_opacity: number;
  auto_detect_meetings: boolean;
  glossary_path: string | null;
  debug_telemetry: boolean;
  hardware_profile: "auto" | "apple_18gb" | "apple_32gb_plus" | "win_6gb_vram" | "win_gpu_12gb" | "cpu_fallback";
}

export type ConfigValue = string | number | boolean | null;
interface PropertyRule {
  type: string | string[];
  default: ConfigValue;
  enum?: ConfigValue[];
  minimum?: number;
  maximum?: number;
  minLength?: number;
}

const properties: Record<string, PropertyRule> = schema.properties;
export const CONFIG_KEYS = Object.keys(properties) as Array<keyof MalbitConfig>;

export function defaultMalbitConfig(): MalbitConfig {
  return Object.fromEntries(CONFIG_KEYS.map((key) => [key, properties[key].default])) as unknown as MalbitConfig;
}

export function validConfigValue(key: string, value: unknown): value is ConfigValue {
  const rule = properties[key];
  if (!rule) return false;
  const types = Array.isArray(rule.type) ? rule.type : [rule.type];
  const type = value === null ? "null" : typeof value;
  if (!types.includes(type)) return false;
  if (rule.enum && !rule.enum.includes(value as ConfigValue)) return false;
  if (typeof value === "number") {
    if (!Number.isFinite(value)) return false;
    if (rule.minimum !== undefined && value < rule.minimum) return false;
    if (rule.maximum !== undefined && value > rule.maximum) return false;
  }
  if (typeof value === "string" && rule.minLength !== undefined && value.length < rule.minLength) return false;
  return true;
}

export function parseMalbitConfig(raw: string): MalbitConfig {
  const config = defaultMalbitConfig();
  try {
    const input: unknown = JSON.parse(raw);
    if (!input || typeof input !== "object" || Array.isArray(input)) return config;
    const values = input as Record<string, unknown>;
    for (const key of CONFIG_KEYS) {
      if (validConfigValue(key, values[key])) {
        (config as unknown as Record<string, ConfigValue>)[key] = values[key];
      }
    }
  } catch {
    // A missing or malformed document renders the same defaults as the engine.
  }
  return config;
}

export function serializeMalbitConfig(config: MalbitConfig): string {
  return JSON.stringify(config, CONFIG_KEYS, 2) + "\n";
}
