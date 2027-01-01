import {
  defaultMalbitConfig,
  CONFIG_KEYS,
  parseMalbitConfig,
  serializeMalbitConfig,
  validConfigValue,
  type ConfigValue,
  type MalbitConfig,
} from "./malbitConfig";

export type FlagConfig = MalbitConfig;
interface FlagBase { key: keyof MalbitConfig; label: string; help: string }
export interface BoolFlagDef extends FlagBase { kind: "bool"; defaultOn: boolean }
export interface NumberFlagDef extends FlagBase {
  kind: "number"; min: number; max: number; step: number; defaultValue: number; unit: string;
}
export interface TextFlagDef extends FlagBase { kind: "text"; placeholder: string }
export type FlagDef = BoolFlagDef | NumberFlagDef | TextFlagDef;

const defaults = defaultMalbitConfig();
export const ENGINE_FLAGS: FlagDef[] = [
  { kind: "bool", key: "debug_telemetry", label: "Debug mode",
    help: "Verbose logging (diagnostics only).", defaultOn: defaults.debug_telemetry },
  { kind: "bool", key: "diarization_enabled", label: "Offline diarization",
    help: "Splits speakers after the meeting. Needs a local model, or it's skipped.", defaultOn: defaults.diarization_enabled },
  { kind: "text", key: "llm_model", label: "Translation model",
    help: "Local model tag. A model change requires restarting Malbit.", placeholder: defaults.llm_model },
  { kind: "number", key: "vad_sensitivity", label: "Speech detection sensitivity",
    help: "Higher values admit quieter speech.", min: 0, max: 1, step: 0.05,
    defaultValue: defaults.vad_sensitivity, unit: "" },
];

export const parseSidecarConfig = parseMalbitConfig;
export const serializeSidecarConfig = serializeMalbitConfig;
export const serializeRendererConfigPayload = serializeMalbitConfig;
export function configsEqual(a: FlagConfig, b: FlagConfig): boolean {
  return serializeMalbitConfig(a) === serializeMalbitConfig(b);
}

export interface ConfigEdit { key: keyof MalbitConfig; value: ConfigValue }
export function configEdits(from: FlagConfig, to: FlagConfig): ConfigEdit[] {
  return CONFIG_KEYS.filter((key) => from[key] !== to[key]).map((key) => ({ key, value: to[key] }));
}

export function applyConfigEdits(base: FlagConfig, edits: ConfigEdit[]): FlagConfig {
  const next = { ...base };
  for (const { key, value } of edits) {
    if (validConfigValue(key, value)) (next as unknown as Record<string, ConfigValue>)[key] = value;
  }
  return next;
}

export function boolFlagChecked(def: BoolFlagDef, value: ConfigValue | undefined): boolean {
  return typeof value === "boolean" ? value : def.defaultOn;
}
export function setBoolFlag(config: FlagConfig, def: BoolFlagDef, checked: boolean): FlagConfig {
  return applyConfigEdits(config, [{ key: def.key, value: checked }]);
}
export function getNumberFlag(def: NumberFlagDef, value: ConfigValue | undefined): number {
  return typeof value === "number" && Number.isFinite(value)
    ? Math.min(def.max, Math.max(def.min, value)) : def.defaultValue;
}
export function setNumberFlag(config: FlagConfig, def: NumberFlagDef, value: number): FlagConfig {
  const bounded = Number.isFinite(value) ? Math.min(def.max, Math.max(def.min, value)) : def.defaultValue;
  return applyConfigEdits(config, [{ key: def.key, value: Math.round(bounded * 100) / 100 }]);
}
export function getTextFlag(value: ConfigValue | undefined): string {
  return typeof value === "string" ? value : "";
}
export function setTextFlag(config: FlagConfig, def: TextFlagDef, value: string): FlagConfig {
  return applyConfigEdits(config, [{ key: def.key, value: value.trim() || defaults[def.key] }]);
}
