Generated native helpers are staged here before a macOS bundle build.
Tauri externalBin maps target-suffixed inputs to Malbit.app/Contents/MacOS,
outside Resources, and removes the target suffix from their bundled names.
Run audiocap/build.sh and scripts/install.sh, or scripts/build_release_bundle.sh.
