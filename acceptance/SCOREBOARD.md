# Public caption scoreboard

On macOS with the acceptance dependencies and pinned model cache in place, use the existing isolated file replay. Keep the desktop unlocked so the harness can observe the caption window. WAV input goes straight to the capture helper with speaker playback disabled.

```sh
scripts/scoreboard --repeat 1
scripts/scoreboard --repeat 1 --full-pinned-speech
scripts/scoreboard --compare /path/to/baseline/scoreboard.json /path/to/candidate/scoreboard.json
scripts/scoreboard --prepare-long
```

The first command uses two FLEURS clips, one HiKE clip at each switching level, three ESC-10 sounds, and digital silence. The second uses the full pinned 100-clip FLEURS control and 1,121-clip HiKE test shard, plus the same noise and silence cases. The full option stages the inputs locally and takes substantially longer. The harness verifies downloads before replay and keeps recordings local.

A completed run writes `scoreboard.json` and `scoreboard.md` in the printed evidence directory. The JSON records the build, hardware, model cache digests, input hashes, references, and observed caption text. The harness collects observations through Stop after a 12-second wait once input ends. Accuracy uses the last confirmed wording of each observed row. Source and translation delay use the first confirmation relative to the end of the input, so captions rendered before the end can have negative delay. Draft erasure covers observed transcript rows that reach confirmation. Peak resident memory measures the sampled app process tree.

The comparison command requires matching audio, references, scoring versions, hardware, and network mode, along with complete input and snapshot evidence. It compares clip-paired changes for each direction and corpus type. Metrics use measured pairs, and confidence intervals require at least two pairs. Use these descriptive results to inspect changes. Model selection requires a separate decision against the benchmark criteria.

Running without `--repeat 1` attempts an additional network-restricted replay. The current macOS restriction has blocked the WebView's loopback connection, so offline HUD behavior is still unverified. The long-input command rebuilds and verifies the fixed ten-minute WAV and its source timeline. A RTFx result requires a separate completed replay with a complete durable record.

In an isolated batch environment, use `python batch.py /path/to/fleurs-bilingual-10m.wav --warm-model --report-rtfx` from `sidecar/`. The RTFx measurement includes pipeline startup and finalization and excludes input decoding and translation warmup. Caption timing and text still require the HUD replay above.

These public inputs measure read speech, scripted switching between Korean and English, selected environmental noise, and silence. Translation scores use public reference text. Real meetings, far-field Korean, other supported environments, human translation quality, and usable minutes require separate evaluation.

Input sources and attribution are recorded in the pinned provisioning scripts. FLEURS is distributed under [CC BY 4.0](https://huggingface.co/datasets/google/fleurs), HiKE under [Apache 2.0](https://huggingface.co/datasets/thetaone-ai/HiKE), and the selected [ESC-10 files](https://github.com/karolpiczak/ESC-50/blob/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/LICENSE) include CC BY and CC0 attributions.
