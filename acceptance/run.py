"""Build and drive the isolated macOS caption window with public audio."""

import argparse
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path

from acceptance.inputs import prepare_inputs
from sidecar.integrity import verify_known_model


ROOT = Path(__file__).resolve().parents[1]
CAPTIONS = "MALBIT_RENDERED_CAPTIONS="
CONTROL = "MALBIT_ACCEPTANCE_CONTROL="
INPUT_END = "MALBIT_ACCEPTANCE_INPUT_END_MS="
WINDOW = "MALBIT_CAPTION_WINDOW="
TRIPLE = "aarch64-apple-darwin"


def build(stage, profile):
    helpers = stage / "helpers"
    # A clean checkout has no ignored bundle-helper binaries. Use the same
    # source build as packaging so the test bundle cannot pick up stale helpers.
    subprocess.run(
        ["bash", str(ROOT / "scripts/build_macos_native_helpers.sh"),
         "--source", str(ROOT / "audiocap"), "--output", str(helpers)],
        check=True,
    )
    subprocess.run(
        ["rustc", "-O", str(ROOT / "packaging/malbit-sidecar-launcher.rs"),
         "-o", str(helpers / "malbit-sidecar-launcher")],
        check=True,
    )
    paths = sorted(helpers.iterdir())
    for path in paths:
        path.rename(path.with_name(f"{path.name}-{TRIPLE}"))
    subprocess.run(["pnpm", "exec", "vite", "build", "--outDir", str(stage / "web")], check=True)
    config = stage / "tauri.json"
    config.write_text(json.dumps({
        "build": {"beforeBuildCommand": "", "frontendDist": str(stage / "web")},
        "bundle": {"resources": None, "createUpdaterArtifacts": False,
                   "externalBin": [str(path) for path in paths]},
    }))
    target = Path("/tmp/malbit-accept-cargo-20261231")
    subprocess.run(
        ["pnpm", "exec", "tauri", "build", "--debug", "--bundles", "app", "--no-sign",
         "--features", "isolated-replay", "--config", str(config)],
        env=dict(os.environ, MALBIT_REPLAY_ROOT=str(profile), CARGO_TARGET_DIR=str(target)),
        check=True,
    )
    return target / "debug/bundle/macos/Malbit.app/Contents/MacOS/malbit"


def stage_silero(source_root, staged_sidecar):
    relative = Path("models/silero_vad.onnx")
    source = source_root / relative
    if source.is_symlink() or not source.is_file():
        raise ValueError("acceptance requires the pinned Silero VAD model")
    output = staged_sidecar / relative
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, output)
    verify_known_model(str(output))


NETWORK_CUT = '(deny network-outbound)(allow network-outbound (remote ip "localhost:*"))'


def verify_replay_storage(sandbox, python, sidecar, support, env):
    subprocess.run(
        [*sandbox, str(python), "-IB", "-c",
         "import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
         "from platform_os import ensure_private_data_root; "
         "ensure_private_data_root(Path(sys.argv[2]).resolve())",
         str(sidecar), str(support)],
        cwd=sidecar, env=env, check=True, timeout=15,
    )


def launch(stage, profile, binary, *, network_cut=False):
    support = profile / "support"
    home = profile / "home"
    for name in (support, home, profile / "tmp", stage / "sidecar", stage / "glossary"):
        name.mkdir()
    probe = profile / "sandbox-probe"
    probe.touch()
    for entry in subprocess.check_output(["git", "ls-files", "-z", "sidecar"]).split(b"\0"):
        if not entry:
            continue
        relative = Path(os.fsdecode(entry))
        if (len(relative.parts) > 1 and relative.parts[1] == "tests"
                or relative.suffix not in {".py", ".json", ".sql"}):
            continue
        if any(".local." in part or part in {"review", "recordings", ".context"} for part in relative.parts):
            continue
        source = ROOT / relative
        if source.is_symlink():
            raise ValueError("unexpected symlink in sidecar source")
        destination = stage / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    stage_silero(ROOT / "sidecar", stage / "sidecar")
    (stage / "sidecar/.venv312").symlink_to(ROOT / "sidecar/.venv312", target_is_directory=True)
    owner_home = Path.home()
    caches = [(".cache/huggingface", owner_home / ".cache/huggingface"),
              (".ollama/models", owner_home / ".ollama/models")]
    for name, source in caches:
        destination = home / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(source, target_is_directory=True)
    config = support / "config.json"
    env = dict(
        HOME=str(home), CFFIXED_USER_HOME=str(home), TMPDIR=str(profile / "tmp"),
        MALBIT_APPLICATION_SUPPORT_DIR=str(support), MALBIT_CONFIG_PATH=str(config),
        PATH=os.defpath + ":/opt/homebrew/bin",
    )
    protected = [
        owner_home / "Library/Application Support", ROOT / "recordings",
        ROOT / "review", ROOT / ".context", ROOT / "glossary",
    ]
    policies = ["(version 1)", "(allow default)",
                f"(deny file-read-data (literal {json.dumps(str(probe))}))"]
    policies.extend(f"(deny file-read* file-write* (subpath {json.dumps(str(path))}))"
                    for path in protected)
    policies.extend(f"(deny file-write* (subpath {json.dumps(str(path.resolve()))}))"
                    for _, path in caches)
    if network_cut:
        policies.append(NETWORK_CUT)
        subprocess.run(
            ["/usr/bin/sandbox-exec", "-p", "".join(policies), "/usr/bin/python3", "-c",
             "import errno, socket\n"
             "with socket.socket() as probe:\n"
             "    probe.settimeout(2)\n"
             "    result = probe.connect_ex(('192.0.2.1', 443))\n"
             "    if result not in (errno.EPERM, errno.EACCES):\n"
             "        raise RuntimeError(f'external socket policy was not enforced: {result}')\n"
             "with socket.socket() as local:\n"
             "    local.bind(('127.0.0.1', 0))\n"
             "    local.listen()\n"
             "    socket.create_connection(local.getsockname(), timeout=2).close()\n"],
            check=True,
        )
    sandbox = ["/usr/bin/sandbox-exec", "-p", "".join(policies)]
    sidecar = stage / "sidecar"
    verify_replay_storage(sandbox, sidecar / ".venv312/bin/python", sidecar, support, env)
    print("Verified backup exclusion in the isolated replay profile.", flush=True)
    config.write_text(json.dumps({
        "MALBIT_SIDECAR_DIR": str(sidecar),
        "MALBIT_AUTO_SUMMARY": "1",
    }))
    process = subprocess.Popen(
        [*sandbox, str(binary),
         "--isolate-owner-data", "--observe-caption-window"],
        cwd=stage, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
    )
    return process, support


def normalized(text):
    return "".join(char.lower() for char in text if char.isalnum())


def capture_evidence(root, before):
    sessions = {path for path in root.glob("*") if path.is_dir()} - before
    evidence = {"capture_sessions": len(sessions)}
    if len(sessions) != 1:
        return evidence
    session = sessions.pop()
    pcm = session / "mic.pcm"
    try:
        if pcm.is_file():
            size = pcm.stat().st_size
            if size % 2 == 0:
                evidence["raw_mic_file_samples"] = size // 2
    except OSError:
        pass
    try:
        record = json.loads((session / "session.json").read_text())
    except (OSError, ValueError):
        return evidence
    if not isinstance(record, dict):
        return evidence
    counts = record.get("channel_sample_counts") or {}
    artifacts = record.get("artifact_status") or {}
    faults = record.get("capture_faults")
    if isinstance(counts, dict) and type(counts.get("mic")) is int and counts["mic"] >= 0:
        evidence["recorded_mic_samples"] = counts["mic"]
    if isinstance(artifacts, dict):
        for stage in ("asr", "mt"):
            status = artifacts.get(stage)
            if isinstance(status, dict) and type(status.get("completed")) is int and status["completed"] >= 0:
                evidence[f"recorded_{stage}_completed"] = status["completed"]
    if isinstance(faults, list):
        evidence["capture_fault_count"] = len(faults)
    if type(record.get("record_complete")) is bool:
        evidence["record_complete"] = record["record_complete"]
    return evidence


def terms_preserved(text, terms):
    # Units can touch their numeric value and Korean particles. Preserve case
    # and avoid matching a term inside a longer Latin word.
    return all(re.search(r"(?<![A-Za-z])" + re.escape(term) + r"(?![A-Za-z])", text)
               for term in terms)


def process_tree(root):
    rows = [tuple(map(int, line.split())) for line in subprocess.check_output(
        ["ps", "-axo", "pid=,ppid=,rss="], text=True,
    ).splitlines()]
    family = {root}
    while True:
        expanded = family | {pid for pid, parent, _ in rows if parent in family}
        if expanded == family:
            return {pid: rss for pid, _, rss in rows if pid in family}
        family = expanded


def process_start(pid):
    result = subprocess.run(["ps", "-p", str(pid), "-o", "lstart="],
                            capture_output=True, text=True)
    return result.stdout.strip()


def run(stage, profile, binary, clips, expectations, *, scoreboard_identity=None, network_cut=False):
    scoreboard = scoreboard_identity is not None
    if scoreboard:
        from acceptance.scoreboard import record_confirmation, results_table, score_clip
    process, support = launch(stage, profile, binary, network_cut=network_cut)
    events = queue.Queue()

    def collect():
        with (stage / "app.log").open("w") as log:
            for line in process.stdout:
                log.write(line)
                log.flush()
                if any(key in line for key in (CAPTIONS, CONTROL, INPUT_END, WINDOW)):
                    events.put(line.strip())

    reader = threading.Thread(target=collect, daemon=True)
    reader.start()
    peak = 0
    sampled = 0.0
    window_state = {}
    seen = {}
    confirmed = {}
    drafts = {}
    visible_text = set()
    scores = []
    input_end = None

    def receive(deadline):
        nonlocal peak, sampled, window_state, input_end
        if time.monotonic() - sampled >= 0.5:
            peak = max(peak, sum(process_tree(process.pid).values()))
            sampled = time.monotonic()
        if process.poll() is not None:
            raise RuntimeError(f"isolated app exited {process.returncode}; see app.log")
        try:
            line = events.get(timeout=min(1, max(0, deadline - time.monotonic())))
            if WINDOW in line:
                window_state = json.loads(line.split(WINDOW, 1)[1])
            if INPUT_END in line:
                input_end = float(line.split(INPUT_END, 1)[1])
            if CAPTIONS in line:
                for row in json.loads(line.split(CAPTIONS, 1)[1]):
                    if scoreboard:
                        record_confirmation(confirmed, row)
                    if scoreboard and row["kind"] != "error":
                        visible_text.add(row["text"])
                    if scoreboard and row.get("lineage"):
                        revisions = drafts.setdefault(row["lineage"], [])
                        observation = (row["text"], row["draft"] or row["kind"] == "draft")
                        if not revisions or revisions[-1] != observation:
                            revisions.append(observation)
                    if not row["draft"]:
                        seen.setdefault((row["kind"], row["language"], row["text"]), row["observedAt"])
            return line
        except queue.Empty:
            return ""

    def press(action):
        pending = support / "acceptance-pending"
        pending.write_text(action)
        pending.replace(support / "acceptance-control")

    def command(action, limit, *, required=True):
        deadline = time.monotonic() + limit
        while time.monotonic() < deadline:
            press(action)
            callback_deadline = min(deadline, time.monotonic() + 2)
            while time.monotonic() < callback_deadline:
                line = receive(callback_deadline)
                if CONTROL not in line:
                    continue
                if line.endswith("=true"):
                    return True
                time.sleep(0.25)
                break
        if required:
            raise RuntimeError(f"caption window did not offer {action}")
        return False

    def minutes():
        return {path for path in support.rglob("minutes.docx") if path.stat().st_size > 0}

    checks = {}
    session_root = support / "sessions"
    try:
        command("prepare", 45)
        for clip in clips:
            previous_sessions = {path for path in session_root.glob("*") if path.is_dir()}
            try:
                with wave.open(str(clip.path), "rb") as input_wav:
                    input_samples = input_wav.getnframes()
            except (OSError, EOFError, wave.Error):
                input_samples = None
            peak = 0
            window_state = {}
            seen.clear()
            confirmed.clear()
            drafts.clear()
            visible_text.clear()
            input_end = None
            while not events.empty():
                events.get_nowait()
            shutil.copyfile(clip.path, support / "acceptance.wav")
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline:
                command("record", 5, required=False)
                settle = min(deadline, time.monotonic() + 4)
                while time.monotonic() < settle:
                    if window_state.get("button"):
                        break
                    receive(settle)
                else:
                    continue
                break
            else:
                raise RuntimeError("caption window never entered recording")
            source, target = clip.direction.split("-")
            multilingual = scoreboard and clip.kind != "speech"
            deadline = time.monotonic() + 100
            next_reveal = 0.0
            observation_end = None
            while time.monotonic() < deadline:
                receive(deadline)
                if (window_state.get("visibility") == "hidden"
                        and time.monotonic() >= next_reveal):
                    # Restore the real WebView. The caption reader still
                    # rejects hidden, clipped and occluded text.
                    command("reveal", min(2, max(0, deadline - time.monotonic())), required=False)
                    next_reveal = time.monotonic() + 2
                sources = [(text, stamp) for (kind, lang, text), stamp in seen.items()
                           if kind == "source" and (lang == source or multilingual)]
                targets = [(text, stamp) for (kind, lang, text), stamp in seen.items()
                           if kind == "target" and (lang == target or multilingual)]
                source_ok = normalized(clip.source) in normalized(" ".join(text for text, _ in sources))
                text = " ".join(text for text, _ in targets)
                target_ok = bool(re.search(r"[가-힣]" if target == "ko" else r"[A-Za-z]", text))
                terms_ok = terms_preserved(text, expectations.get(clip.path.stem, clip.terms))
                if input_end is not None:
                    if scoreboard:
                        if observation_end is None:
                            observation_end = time.monotonic() + 12
                        if time.monotonic() >= observation_end:
                            break
                    elif source_ok and target_ok and terms_ok:
                        break
            try:
                command("snapshot", 10)
                (support / "acceptance.tiff").replace(stage / f"{clip.path.stem}.tiff")
            except (RuntimeError, OSError):
                print(f"{clip.path.stem}: WebView snapshot unavailable", flush=True)
                snapshot_ok = False
            else:
                snapshot_ok = True
            command("stop", 15)
            deadline = time.monotonic() + 15
            while window_state.get("button") and time.monotonic() < deadline:
                receive(deadline)
            if window_state.get("button"):
                raise RuntimeError("caption window remained in recording after Stop")
            prefix = clip.path.stem
            checks[f"{prefix}/input"] = input_end is not None
            checks[f"{prefix}/snapshot"] = snapshot_ok
            capture = {"input_samples": input_samples, **capture_evidence(session_root, previous_sessions)}
            if not multilingual:
                print(json.dumps({
                    "clip": prefix, "source": source_ok, "translation": target_ok,
                    "terms": terms_ok,
                    "input_completed": checks[f"{prefix}/input"],
                    "snapshot": snapshot_ok,
                    "visible_source_rows": len(sources),
                    "visible_translation_rows": len(targets),
                    "capture_at_stop": capture,
                    "peak_process_tree_kib": peak,
                    "caption_seconds": None if not sources or input_end is None else (sources[0][1] - input_end) / 1000,
                    "translation_seconds": None if not targets or input_end is None else (targets[0][1] - input_end) / 1000,
                }), flush=True)
                checks[f"{prefix}/source"] = source_ok
                checks[f"{prefix}/translation"] = target_ok
                checks[f"{prefix}/terms"] = terms_ok
            if scoreboard:
                sources = [(text, stamp) for kind, lang, text, stamp in confirmed.values()
                           if kind == "source" and (lang == source or multilingual)]
                targets = [(text, stamp) for kind, lang, text, stamp in confirmed.values()
                           if kind == "target" and (lang == target or multilingual)]
                score = score_clip(
                    clip, sources, targets, drafts,
                    input_end=input_end, peak_kib=peak, visible_text=visible_text,
                )
                if clip.kind == "noise":
                    checks[f"{prefix}/quiet"] = not score["unexpected_caption"]
                score["capture_at_stop"] = capture
                scores.append(score)
                print(json.dumps({"network_cut": network_cut, **score}, ensure_ascii=False), flush=True)
        if scoreboard:
            evidence_complete = all(
                checks[f"{clip.path.stem}/{check}"] for clip in clips for check in ("input", "snapshot")
            )
            (stage / "scoreboard.json").write_text(json.dumps(
                {**scoreboard_identity, "network_cut": network_cut, "clips": scores,
                 "evidence_complete": evidence_complete}, indent=2, ensure_ascii=False,
            ) + "\n", encoding="utf-8")
            table = results_table(scores)
            (stage / "scoreboard.md").write_text(table, encoding="utf-8")
            print(table, flush=True)
        else:
            deadline = time.monotonic() + 120
            while not minutes() and time.monotonic() < deadline:
                receive(deadline)
            minutes_ok = bool(minutes())
            print(json.dumps({"minutes": minutes_ok}), flush=True)
            checks["minutes"] = minutes_ok
        return checks
    finally:
        owned = {pid: process_start(pid) for pid in process_tree(process.pid) if pid != process.pid}
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        for pid, started in owned.items():
            if started and process_start(pid) == started:
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        reader.join(timeout=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-terms", type=Path, help="Override expected terms for a fault run")
    parser.add_argument("--clip", help="Run a focused diagnostic on one acceptance clip")
    parser.add_argument("--repeat", type=int, default=1, help="Run fresh isolated profiles using one build")
    parser.add_argument("--compare-baseline", type=Path,
                        help="Fail the cleanup gate only if a previously passing check now fails")
    parser.add_argument("--allow-dirty", action="store_true", help="Run exploratory checks without a commit baseline")
    parser.add_argument(
        "--scoreboard", action="store_true",
        help="Measure public FLEURS clips. One run is online only. Two include a network-restricted trial.",
    )
    parser.add_argument("--fleurs-only", action="store_true", help="Limit scoreboard diagnostics to the two FLEURS clips")
    parser.add_argument(
        "--full-pinned-speech", action="store_true",
        help="Replay the full pinned FLEURS control and HiKE test shard instead of smoke samples",
    )
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.scoreboard and (args.repeat > 2 or args.clip or args.compare_baseline or args.expected_terms):
        parser.error("the scoreboard requires one or two runs with the frozen public audio")
    if args.fleurs_only and not args.scoreboard:
        parser.error("--fleurs-only applies only to the scoreboard")
    if args.full_pinned_speech and (not args.scoreboard or args.fleurs_only):
        parser.error("--full-pinned-speech requires the mixed-corpus scoreboard")
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"]))
    if dirty and not args.allow_dirty:
        parser.error("commit the source under test before recording an acceptance baseline")
    if args.scoreboard:
        from acceptance.scoreboard import build_identity, verify_model_cache
        model_cache = verify_model_cache(Path.home())
    expectations = json.loads(args.expected_terms.read_text()) if args.expected_terms else {}
    stage = Path(tempfile.mkdtemp(prefix="malbit-accept-")).resolve()
    print(f"acceptance evidence: {stage}", flush=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    print(f"commit: {commit}{'+dirty' if dirty else ''}", flush=True)
    clips = prepare_inputs(stage, public_only=args.scoreboard, full_fleurs=args.full_pinned_speech)
    if args.scoreboard and not args.fleurs_only:
        from acceptance.corpus import stage_extended_inputs
        from scripts.fetch_scoreboard_inputs import ESC_FILES, HIKE_FILE, provision
        provision()
        data = ROOT / "eval/data"
        clips.extend(stage_extended_inputs(
            stage, data / HIKE_FILE, [data / "esc10-test" / name for name, _, _ in ESC_FILES],
            complete_hike=args.full_pinned_speech,
        ))
    if args.clip:
        clips = [clip for clip in clips if clip.path.stem == args.clip]
        if not clips:
            parser.error("unknown acceptance clip")
        print(f"focused diagnostic: {args.clip}", flush=True)
    profile = stage / "profile"
    profile.mkdir()
    binary = build(stage, profile)
    identity = None
    if args.scoreboard:
        identity = build_identity(f"{commit}{'+dirty' if dirty else ''}", binary, model_cache)
        identity["replay_scope"] = "online only" if args.repeat == 1 else "online and network-restricted"
        identity["corpus_scope"] = "full FLEURS control and HiKE" if args.full_pinned_speech else "smoke samples"
        identity["observation_policy"] = "12-second EOF wait, with observations collected through Stop"
        (stage / "scoreboard-build.json").write_text(json.dumps(identity, indent=2) + "\n")
    baseline = json.loads(args.compare_baseline.read_text()) if args.compare_baseline else None
    if args.repeat == 1:
        checks = run(stage, profile, binary, clips, expectations, scoreboard_identity=identity)
    else:
        runs = []
        for index in range(1, args.repeat + 1):
            attempt = stage / f"run-{index}"
            attempt.mkdir()
            print(f"acceptance run {index}: {attempt}", flush=True)
            try:
                runs.append(run(
                    attempt, profile, binary, clips, expectations,
                    scoreboard_identity=identity, network_cut=args.scoreboard and index == 2,
                ))
            finally:
                profile.rename(attempt / "profile")
            if index < args.repeat:
                profile.mkdir()
        checks = {key: all(run_checks[key] for run_checks in runs) for key in runs[0]}
    (stage / "verdicts.json").write_text(json.dumps(checks, indent=2, sort_keys=True) + "\n")
    if args.scoreboard:
        evidence_checks = [passed for key, passed in checks.items()
                           if key.endswith(("/input", "/snapshot"))]
        return 0 if evidence_checks and all(evidence_checks) else 1
    if baseline is None:
        return 0 if all(checks.values()) else 1
    if baseline.keys() != checks.keys() or any(type(value) is not bool for value in baseline.values()):
        parser.error("baseline must contain the same acceptance checks")
    regressions = sorted(key for key, passed in baseline.items() if passed and not checks[key])
    print(json.dumps({"new_failures": regressions}), flush=True)
    return 1 if regressions else 0


if __name__ == "__main__":
    raise SystemExit(main())
