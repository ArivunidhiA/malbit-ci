"""Local-only hardware detection and benchmark-gated model selection.

Hardware detection may recommend candidates for evaluation. Production model
selection is deliberately fail-closed: a profile is selectable only after its
platform-specific benchmark certification has passed every declared gate.
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import hashlib
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable

from platform_paths import platform_id
from release_artifact_authority import (
    AuthorityError,
    selected_profile_sha256,
    verify_release_authority,
)


CommandRunner = Callable[[list[str]], str]


def load_profiles(path: Path, *, signature: Path | None = None,
                  public_key: Path | None = None,
                  require_signature: bool = False) -> dict[str, Any]:
    body = path.read_bytes()
    if signature is None or public_key is None:
        if require_signature:
            raise ValueError("signed model-profile policy is required")
    else:
        try:
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
            raw_signature = base64.b64decode(signature.read_text(encoding="ascii").strip(),
                                             validate=True)
            raw_key = base64.b64decode(public_key.read_text(encoding="ascii").strip(),
                                       validate=True)
            if len(raw_key) != 32:
                raise ValueError("model-profile Ed25519 key must be 32 bytes")
            Ed25519PublicKey.from_public_bytes(raw_key).verify(raw_signature, body)
        except Exception as exc:
            raise ValueError(f"model-profile signature is invalid: {exc}") from exc
    value = json.loads(body)
    if not isinstance(value, dict) or value.get("schema_version") != 2:
        raise ValueError("model-profile policy schema is unsupported")
    return value


def _run(args: list[str]) -> str:
    try:
        return subprocess.check_output(
            args, text=True, stderr=subprocess.DEVNULL, timeout=8
        ).strip()
    except Exception:
        return ""


def _memory_bytes(system: str, runner: CommandRunner) -> int:
    if system == "darwin":
        # Strict launchers intentionally clear PATH.  Use the immutable system
        # tool location rather than silently turning a production Mac into a
        # zero-memory machine when no search path is inherited.
        value = runner(["/usr/sbin/sysctl", "-n", "hw.memsize"])
        return int(value) if value.isdigit() else 0
    if system == "windows":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("memory_load", ctypes.c_ulong),
                ("total_physical", ctypes.c_ulonglong),
                ("available_physical", ctypes.c_ulonglong),
                ("total_page_file", ctypes.c_ulonglong),
                ("available_page_file", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("available_virtual", ctypes.c_ulonglong),
                ("available_extended_virtual", ctypes.c_ulonglong),
            ]
        try:
            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.total_physical)
        except Exception:
            return 0
    try:
        return int(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        return 0


def _nvidia_gpus(runner: CommandRunner) -> list[dict[str, Any]]:
    output = runner([
        "nvidia-smi", "--query-gpu=name,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ])
    result = []
    for line in output.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) != 3:
            continue
        try:
            memory = int(float(fields[1])) * 1024**2
        except ValueError:
            memory = 0
        result.append({"name": fields[0], "vendor": "nvidia",
                       "memory_bytes": memory, "driver": fields[2]})
    return result


def _windows_native_inventory(
    runner: CommandRunner, helper: Path | str = "malbit-hardware-inventory.exe",
) -> dict[str, Any] | None:
    """Read the bounded native Windows hardware authority.

    Production hardware admission must not depend on PowerShell/CIM output:
    policy, execution aliases and localized serialization can all change that
    output independently of the hardware.  The bundled helper obtains memory
    and OS build from Win32/NT APIs and adapter identity/memory from DXGI.
    Anything missing or malformed is an invalid authority, never an empty but
    otherwise admissible inventory.
    """
    raw = runner([str(helper), "--json"])
    if not raw:
        return None
    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(decoded, dict):
        return None
    if (decoded.get("schema_version") != 1
            or decoded.get("authority") != "windows_native_dxgi_v1"):
        return None
    memory = decoded.get("memory_bytes")
    build = decoded.get("windows_build")
    cpu = decoded.get("cpu")
    gpus = decoded.get("gpus")
    if (not isinstance(memory, int) or memory <= 0
            or not isinstance(build, int) or build <= 0
            or not isinstance(cpu, dict)
            or not isinstance(cpu.get("logical_cores"), int)
            or cpu["logical_cores"] <= 0
            or not isinstance(gpus, list)):
        return None
    normalized_gpus = []
    for gpu in gpus:
        if not isinstance(gpu, dict):
            return None
        shared_memory = gpu.get("shared_memory_bytes")
        software = gpu.get("software")
        if (not isinstance(gpu.get("name"), str) or not gpu["name"].strip()
                or gpu.get("vendor") not in {"nvidia", "amd", "intel", "microsoft", "unknown"}
                or not isinstance(gpu.get("memory_bytes"), int)
                or gpu["memory_bytes"] < 0
                or not isinstance(shared_memory, int) or shared_memory < 0
                or not isinstance(software, bool)
                or not isinstance(gpu.get("vendor_id"), int)
                or not isinstance(gpu.get("device_id"), int)
                or not isinstance(gpu.get("luid"), str) or not gpu["luid"]):
            return None
        normalized_gpus.append({
            "name": gpu["name"].strip(),
            "vendor": gpu["vendor"],
            "memory_bytes": gpu["memory_bytes"],
            "shared_memory_bytes": shared_memory,
            "vendor_id": gpu["vendor_id"],
            "device_id": gpu["device_id"],
            "luid": gpu["luid"],
            "software": software,
            "driver": "",
        })
    return {
        "memory_bytes": memory,
        "windows_build": build,
        "cpu": {
            "name": str(cpu.get("name") or "Windows native CPU"),
            "logical_cores": cpu["logical_cores"],
        },
        "gpus": normalized_gpus,
    }


def detect_capabilities(
    *,
    system: str | None = None,
    machine: str | None = None,
    runner: CommandRunner = _run,
    disk_root: Path | None = None,
    backend_self_tests: dict[str, dict[str, Any]] | None = None,
    windows_hardware_helper: Path | str = "malbit-hardware-inventory.exe",
) -> dict[str, Any]:
    system_name = (system or platform.system()).lower()
    machine_name = machine or platform.machine()
    windows_inventory = (
        _windows_native_inventory(runner, windows_hardware_helper)
        if system_name == "windows" else None
    )
    native_windows_authority_valid = (
        system_name != "windows" or windows_inventory is not None
    )
    if system_name == "windows":
        memory = int((windows_inventory or {}).get("memory_bytes") or 0)
        gpus = list((windows_inventory or {}).get("gpus") or [])
    else:
        memory = _memory_bytes(system_name, runner)
        gpus = _nvidia_gpus(runner)
    # `inference_backends` contains only locally proven runtimes. Hardware-name
    # inference belongs in `backend_candidates` and can never activate a model
    # profile until the bundled runtime's self-test promotes it to verified.
    backends = ["cpu"]
    backend_candidates = []
    if system_name == "darwin" and machine_name.lower() in {"arm64", "aarch64"}:
        backends.insert(0, "mlx")
    if any(gpu["vendor"] == "nvidia" for gpu in gpus):
        backend_candidates.append("cuda")
    if system_name == "windows" and any(
        gpu["vendor"] in {"amd", "intel", "nvidia"} for gpu in gpus
    ):
        backend_candidates.append("vulkan")
    root = disk_root or Path.cwd()
    try:
        free = shutil.disk_usage(root).free
    except OSError:
        free = 0
    proofs = backend_self_tests or {}
    for backend, evidence in sorted(proofs.items()):
        if evidence.get("status") == "passed" and backend in {"cuda", "vulkan", "openvino"}:
            backends.insert(0, backend)
    result = {
        "schema_version": 2,
        "platform": platform_id(system_name, machine_name),
        "os": system_name,
        "os_version": platform.version(),
        "architecture": machine_name.lower(),
        "memory_bytes": memory,
        "free_bytes": free,
        "gpus": gpus,
        "inference_backends": list(dict.fromkeys(backends)),
        "backend_candidates": list(dict.fromkeys(backend_candidates)),
        "backend_self_tests": proofs,
        "cpu": ((windows_inventory or {}).get("cpu") if system_name == "windows"
                else {
                    "name": platform.processor() or machine_name,
                    "logical_cores": os.cpu_count() or 0,
                }),
        "network_required_for_inference": False,
        "hardware_authority": (
            "windows_native_dxgi_v1" if native_windows_authority_valid
            and system_name == "windows" else (
                "native_platform_v1" if system_name != "windows" else None
            )
        ),
        "hardware_authority_valid": native_windows_authority_valid,
    }
    if system_name == "windows":
        result["windows_build"] = (windows_inventory or {}).get("windows_build")
    result["hardware_fingerprint"] = capability_fingerprint(result)
    return result


def capability_fingerprint(capabilities: dict[str, Any]) -> str:
    # Only immutable-ish hardware identity belongs here. Verified backends are
    # deliberately excluded: calibration is what promotes a hardware candidate
    # into a verified backend, so including it would make the fingerprint
    # change as a side effect of successful calibration.
    stable = {
        "platform": capabilities.get("platform"),
        "architecture": capabilities.get("architecture"),
        "memory_bytes": capabilities.get("memory_bytes"),
        "cpu": capabilities.get("cpu"),
        "gpus": capabilities.get("gpus", []),
    }
    body = json.dumps(stable, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(body).hexdigest()


def profile_digest(profile: dict[str, Any]) -> str:
    body = json.dumps(profile, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


def _capacity_gaps(profile: dict[str, Any], capabilities: dict[str, Any],
                   platform_config: dict[str, Any]) -> list[str]:
    """Where the machine falls short of a profile's size. Ranking input only:
    a gap makes a larger profile less preferred, it never refuses a launch."""
    gaps = []
    hardware = profile.get("hardware", {})
    if capabilities.get("memory_bytes", 0) < int(hardware.get("minimum_memory_bytes", 0)):
        gaps.append("insufficient_memory")
    if capabilities.get("free_bytes", 0) < int(hardware.get("minimum_free_bytes", 0)):
        gaps.append("insufficient_disk")
    if capabilities.get("memory_bytes", 0) < int(
            platform_config.get("minimum_memory_bytes", 0)):
        gaps.append("insufficient_platform_memory")
    minimum_accelerator = int(
        platform_config.get("minimum_accelerator_memory_bytes", 0))
    if minimum_accelerator:
        accelerator_memory = max(
            (int(gpu.get("memory_bytes") or 0)
             for gpu in capabilities.get("gpus", [])
             if isinstance(gpu, dict) and not gpu.get("software", False)),
            default=0,
        )
        if accelerator_memory < minimum_accelerator:
            gaps.append("insufficient_accelerator_memory")
    required = set(hardware.get("one_of_backends", []))
    if required and not required.intersection(capabilities.get("inference_backends", [])):
        gaps.append("no_supported_accelerator")
    return gaps


def _fits(profile: dict[str, Any], capabilities: dict[str, Any],
          platform_config: dict[str, Any]) -> tuple[bool, list[str]]:
    """Platform-integrity refusals only (OS floor, native hardware authority,
    verified backend). Hardware size is ranked by `_capacity_gaps`."""
    reasons = []
    if str(capabilities.get("platform", "")).startswith("windows-"):
        if (capabilities.get("hardware_authority") != "windows_native_dxgi_v1"
                or capabilities.get("hardware_authority_valid") is not True):
            reasons.append("native_hardware_authority_invalid")
        minimum_build = int(platform_config.get("minimum_windows_build", 0))
        build = capabilities.get("windows_build")
        if minimum_build and not isinstance(build, int):
            reasons.append("windows_build_unknown")
        elif minimum_build and build < minimum_build:
            reasons.append("windows_build_unsupported")
    platform_required = set(platform_config.get("required_backends", []))
    if platform_required and not platform_required.intersection(
            capabilities.get("inference_backends", [])):
        reasons.append("platform_backend_not_verified")
    return not reasons, reasons


def select_profile(profiles: dict[str, Any], capabilities: dict[str, Any],
                   *, allow_uncertified: bool = False,
                   calibrations: dict[str, dict[str, Any]] | None = None,
                   require_calibration: bool = True,
                   authority: dict[str, Any] | None = None) -> dict[str, Any]:
    platform_name = str(capabilities.get("platform", ""))
    candidates = []
    rejected = []
    for profile in profiles.get("profiles", []):
        platforms = profile.get("platforms", {})
        platform_config = platforms.get(platform_name)
        if not platform_config:
            rejected.append({"id": profile.get("id"), "reasons": ["platform_not_supported"]})
            continue
        fits, reasons = _fits(profile, capabilities, platform_config)
        certification = profile.get("certification", {}).get(platform_name, {})
        certified = certification.get("status") == "passed"
        if not certified and not allow_uncertified:
            reasons.append("benchmark_not_certified")
        calibration = (calibrations or {}).get(str(profile.get("id")))
        if certified and require_calibration:
            if not calibration or not calibration.get("valid"):
                reasons.append("device_calibration_missing")
            else:
                if (type(calibration.get("schema_version")) is not int
                        or calibration.get("schema_version") != 2):
                    reasons.append("device_calibration_schema_mismatch")
                fingerprint = capabilities.get("hardware_fingerprint") or capability_fingerprint(capabilities)
                if calibration.get("hardware_fingerprint") != fingerprint:
                    reasons.append("device_calibration_hardware_mismatch")
                if calibration.get("profile_id") != profile.get("id"):
                    reasons.append("device_calibration_profile_mismatch")
                if calibration.get("profile_digest") != profile_digest(profile):
                    reasons.append("device_calibration_policy_mismatch")
                if authority is not None:
                    if calibration.get("model_manifest_canonical_sha256") != authority.get(
                        "model_manifest_canonical_sha256"
                    ):
                        reasons.append("device_calibration_model_manifest_mismatch")
                    if calibration.get("profile_policy_canonical_sha256") != authority.get(
                        "profile_policy_canonical_sha256"
                    ):
                        reasons.append("device_calibration_profile_policy_mismatch")
                    if calibration.get("selected_profile_sha256") != selected_profile_sha256(profile):
                        reasons.append("device_calibration_selected_profile_mismatch")
        if not fits or reasons:
            rejected.append({"id": profile.get("id"), "reasons": reasons})
            continue
        fits_machine = not _capacity_gaps(profile, capabilities, platform_config)
        candidates.append((int(profile.get("rank", 0)), profile, platform_config,
                           certified, fits_machine))
    if not candidates:
        return {"selected": None, "valid": False,
                "reason": "no_certified_compatible_profile", "rejected": rejected}
    # Best fit: the largest profile this machine can hold. If none fits, still
    # run the smallest one rather than refusing the machine.
    fitting = [row for row in candidates if row[4]]
    if fitting:
        fitting.sort(key=lambda row: (-row[0], str(row[1].get("id", ""))))
        _, profile, platform_config, certified, _ = fitting[0]
    else:
        candidates.sort(key=lambda row: (row[0], str(row[1].get("id", ""))))
        _, profile, platform_config, certified, _ = candidates[0]
    return {
        "selected": profile["id"],
        "valid": certified,
        "candidate_only": not certified,
        "models": profile.get("models", {}),
        "runtime": platform_config,
        "rejected": rejected,
    }


def select_shadow_candidate(profiles: dict[str, Any],
                            capabilities: dict[str, Any]) -> dict[str, Any]:
    """Recommend what to calibrate without granting production admission.

    Hardware-reported candidates (for example an NVIDIA adapter suggesting
    CUDA) are allowed only in this shadow result. The production `selection`
    above still requires a runtime canary, release certification, and a
    matching local calibration before it can become valid.
    """
    shadow = dict(capabilities)
    shadow["inference_backends"] = list(dict.fromkeys([
        *capabilities.get("inference_backends", []),
        *capabilities.get("backend_candidates", []),
    ]))
    candidate = select_profile(
        profiles, shadow, allow_uncertified=True, require_calibration=False,
    )
    candidate["advisory_only"] = True
    return candidate


def select_certified_bootstrap_profile(profiles: dict[str, Any],
                                       capabilities: dict[str, Any]) -> dict[str, Any]:
    """Select a signed/certified profile before local calibration exists.

    This is deliberately narrower than the UI's shadow candidate: it may use
    native hardware backend *candidates* to decide which certified package to
    download, but it never admits that package for inference.  Production
    selection still goes through ``select_profile(... require_calibration=True)``.
    The caller must have obtained ``profiles`` from ``verify_release_authority``.
    """
    shadow = dict(capabilities)
    shadow["inference_backends"] = list(dict.fromkeys([
        *capabilities.get("inference_backends", []),
        *capabilities.get("backend_candidates", []),
    ]))
    selected = select_profile(
        profiles, shadow, allow_uncertified=False, require_calibration=False,
    )
    selected["bootstrap_only"] = True
    return selected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path)
    parser.add_argument("--profiles-signature", type=Path)
    parser.add_argument("--profiles-public-key", type=Path)
    parser.add_argument("--model-manifest", type=Path)
    parser.add_argument("--model-signature", type=Path)
    parser.add_argument("--model-public-key", type=Path)
    parser.add_argument("--require-profile-signature", action="store_true")
    parser.add_argument("--allow-uncertified", action="store_true")
    parser.add_argument("--calibration", type=Path,
                        help="locally generated, content-free calibration JSON")
    parser.add_argument("--windows-hardware-helper", type=Path,
                        help="bundled native Win32/DXGI inventory helper")
    args = parser.parse_args(argv)
    calibration = None
    if args.calibration:
        calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    capabilities = detect_capabilities(
        backend_self_tests=(calibration or {}).get("backend_self_tests"),
        windows_hardware_helper=(
            args.windows_hardware_helper or "malbit-hardware-inventory.exe"
        ),
    )
    result: dict[str, Any] = {"capabilities": capabilities}
    if args.profiles:
        try:
            authority = None
            authority_inputs = (
                args.model_manifest, args.model_signature, args.model_public_key,
                args.profiles_signature, args.profiles_public_key,
            )
            if args.require_profile_signature:
                if any(path is None for path in authority_inputs):
                    raise ValueError("strict v2 model/profile authority inputs are incomplete")
                authority = verify_release_authority(
                    model_path=args.model_manifest,
                    model_signature_path=args.model_signature,
                    model_public_key_path=args.model_public_key,
                    profile_path=args.profiles,
                    profile_signature_path=args.profiles_signature,
                    profile_public_key_path=args.profiles_public_key,
                    platform=capabilities["platform"],
                )
                profiles = authority["profile_document"]
            else:
                profiles = load_profiles(
                    args.profiles, signature=args.profiles_signature,
                    public_key=args.profiles_public_key,
                    require_signature=False,
                )
        except (OSError, ValueError, AuthorityError, json.JSONDecodeError) as exc:
            print(json.dumps({"capabilities": capabilities, "selection": {
                "selected": None, "valid": False,
                "reason": f"profile_policy_invalid:{exc}",
            }}, indent=2, sort_keys=True))
            return 2
        calibrations = ({str(calibration.get("profile_id")): calibration}
                        if calibration else None)
        result["selection"] = select_profile(
            profiles, capabilities, allow_uncertified=args.allow_uncertified,
            calibrations=calibrations, authority=authority)
        result["candidate_selection"] = select_shadow_candidate(
            profiles, capabilities)
        if authority is not None:
            result["authority"] = {
                key: authority[key] for key in (
                    "schema_version", "valid", "platform", "release_identity",
                    "model_release", "model_manifest_canonical_sha256",
                    "profile_policy_canonical_sha256", "model_key_fingerprint",
                    "profile_key_fingerprint", "artifacts",
                )
            }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
