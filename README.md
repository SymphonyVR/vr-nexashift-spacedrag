# NexaShift

A lightweight, headless `#![no_std]` Rust utility for 1:1 3D SteamVR playspace dragging (`space_drag`), designed for **~0.0% idle CPU usage** and native headset-frame responsiveness both in-game and inside the SteamVR Dashboard.

## Highlights

- **1:1 Playspace Dragging & Hand Intercalation:** Grab any point in 3D space with Left or Right controller without cumulative floating-point drift. Pressing the opposite hand's drag binding cancels the current hand and hands off seamlessly at the current pose with zero jump.
- **Explicit Left/Right & Reset Bindings:** Exposes separate `Space Drag (Left)` and `Space Drag (Right)` actions plus optional `Reset Height (Y)`, `Reset Sides (X/Z)`, and `Reset Position (All)` actions in SteamVR's Controller Bindings UI.
- **Works In-Game & in the SteamVR Dashboard:** Normal SteamVR background apps stop receiving controller actions whenever the Dashboard opens. NexaShift automatically falls back to reading your bound controller buttons from SteamVR's shared memory so you can drag anywhere.
- **~0.0% Idle CPU at Headset Refresh Rate:** Uses a high-resolution OS timer (every `8–12 ms`, matching `90–144 Hz` headsets) and checks only a few bytes of read-only shared memory with runtime-detected SIMD (`fearless_simd`), skipping SteamVR's heavier input API until a button actually changes.
- **Safe Persistence with Virtual Desktop / Read-Only Chaperone Fallback:** Active dragging uses `ShowWorkingSetPreview` for zero-commit frame smoothness. On the first release, NexaShift verifies that `CommitWorkingCopy` actually persisted before calling `HideWorkingSetPreview` (deferred while the Dashboard is open). When SteamVR fails to persist (e.g., `driver_oculus.vrchap` under Virtual Desktop), NexaShift switches once to session-preview mode so your dragged pose stays put across releases with zero extra commit churn.
- **Zero Heap Allocations (`#![no_std]`):** Written in pure `#![no_std]` Rust without `alloc`, calling OpenVR and OS APIs directly via C FFI.

## Default Controls

Defined in [manifest/actions.json](manifest/actions.json) and editable anytime in SteamVR's **Controller Bindings** UI (`Space Drag (Left)` and `Space Drag (Right)` are bound separately; `Reset Height (Y)`, `Reset Sides (X/Z)`, and `Reset Position (All)` are left unbound by default so game inputs are never blocked):

| Controller Profile | Click & Hold | Double-Press & Hold |
| --- | --- | --- |
| **Oculus Touch / Pico / Quest** | Left or Right **Joystick Click** | Left **Y** or Right **B** |
| **Valve Index (Knuckles)** | Left or Right **Thumbstick Click** | Left or Right **B** |
| **HTC Vive Wands** | Left or Right **Trackpad Click** | Left or Right **Menu Button** |
| **Windows Mixed Reality** | Left or Right **Joystick Click** | Left or Right **Menu Button** |

## Quick Start

### Requirements

- **SteamVR** running (tested on Windows; Linux OS bindings are also included in [src/platform.rs](src/platform.rs)).
- **Rust** toolchain (`cargo`, edition 2024).

### Build & Run

```powershell
# Build optimized release binary
cargo build --release

# Start the background daemon
.\target\release\nexashift.exe
```

Keep the [manifest/](manifest/) directory accessible from the working directory (or alongside the executable) so SteamVR can load `manifest/actions.json` and the default binding files.

### Auto-Start with SteamVR

Running `nexashift.exe` while SteamVR is **not** running automatically registers `manifest/nexashift.vrmanifest` and enables SteamVR auto-launch (updating `appconfig.json` and `vrappconfig/nexashift.spacedrag.vrappconfig` directly, no SteamVR connection required).

You can also manage auto-launch explicitly at any time, whether SteamVR is running or not:

```powershell
# Register manifest/nexashift.vrmanifest and enable SteamVR auto-launch
.\target\release\nexashift.exe --install

# Remove NexaShift from SteamVR auto-launch
.\target\release\nexashift.exe --uninstall
```

You can also toggle it anytime inside SteamVR under **Settings → Startup/Shutdown → Choose Startup Overlay Apps** (`NexaShift`).

> **Note:** [manifest/nexashift.vrmanifest](manifest/nexashift.vrmanifest) points to `../target/release/nexashift.exe` by default. If you move the executable elsewhere, keep `manifest/` next to it and update `binary_path_windows` (or `binary_path_linux`) inside `nexashift.vrmanifest` before running `--install`.

### CLI Modes

```text
nexashift [--install | --uninstall | --probe | --poc | --bench | --help]
```

- *(no flags)* — If SteamVR is running, starts the background daemon attached to it; otherwise registers NexaShift for SteamVR auto-launch and exits cleanly.
- `--install` / `--uninstall` — Registers or removes NexaShift from SteamVR's startup overlay apps (`manifest/nexashift.vrmanifest`) directly via SteamVR config files, without requiring SteamVR to be running.
- `--probe` — Read-only diagnostic check reporting OpenVR runtime version, validated/discovered shared-memory layout, trust status, and watched slot counts without moving your playspace.
- `--poc` — Runs a 120-frame live movement test in memory, verifies readback accuracy, and restores your original playspace.
- `--bench` — Runs a 5-second idle benchmark followed by a 5-second simulated drag benchmark, reporting wakeup rate, CPU cycles/time, memory usage, and latency.
- `--help`, `-h` — Prints CLI usage and the runtime-detected SIMD level.

## How It Works

1. **Validated Shared-Memory Discovery & Recovery:** Instead of relying blindly on hardcoded SteamVR internal offsets, NexaShift validates known layout descriptors (`VirtualQuery` region size/alignment checks and OpenVR handle anchors) at startup and automatically probes shifted layouts or recovers (`5s -> 15s -> 60s` backoff with periodic 60-second cross-checks) if SteamVR updates or reloads bindings.
2. **Idle Watching:** NexaShift maps SteamVR's read-only shared memory only for your bound Space Drag buttons and wakes on a high-resolution timer (`8–12 ms`), skipping `UpdateActionState`/`GetDigitalActionData` calls until a button actually changes.
3. **Active Dragging:** Once you press a drag button, the loop switches to compositor frame sync (`WaitFrameSync`), evaluates validated shared-memory bindings directly alongside live controller tracking poses, and applies `1:1` inverse motion relative to your starting anchor pose—so there is zero frame-to-frame drift.
4. **Dashboard Fallback & OpenVR Safety:** When SteamVR marks action data as inactive while the Dashboard is open, NexaShift continues evaluating the validated shared-memory button slots (including the 500 ms double-press detector for `B`/`Y` or Menu buttons). If a future SteamVR build changes shared memory beyond validated discovery, NexaShift falls back to public OpenVR input rather than guessing offsets.
5. **Preserves Position on App Exit (Restores Center on SteamVR Shutdown):** While you hold the drag button, updates stay in SteamVR's working-set preview (`ShowWorkingSetPreview`). When you release (or once you close the SteamVR Dashboard if you dragged inside it), NexaShift commits the final pose via `CommitWorkingCopy` and calls `HideWorkingSetPreview` so `vrserver` clears its preview-process lock—meaning closing or killing NexaShift mid-session never snaps your height or playspace back. Only when SteamVR itself emits `VR_EVENT_QUIT` does NexaShift restore your startup room center before acknowledging quit.

## Tests

```powershell
cargo test
cargo check --target x86_64-unknown-linux-gnu
```

## Project Structure

- [src/main.rs](src/main.rs) — `#![no_std]` entry point, `--poc` / `--bench` runners, and daemon event loop.
- [src/state.rs](src/state.rs) — Pure state machine (`DragStateMachine`) handling anchor capture, single-hand lock, and tracking-loss recovery.
- [src/math.rs](src/math.rs) — 3D rigid transform matrices (`HmdMatrix34_t`) and runtime-detected `fearless_simd` math helpers.
- [src/openvr.rs](src/openvr.rs) — Raw OpenVR C ABI vtable structs, shared-memory input watcher, and binding resolver.
- [src/platform.rs](src/platform.rs) — Windows & Linux `#![no_std]` OS layer (DLL loading, high-res timers, shared memory, monotonic clock, process stats).
- [manifest/](manifest/) — OpenVR action manifest, `.vrmanifest`, and default bindings for supported controllers.

## Credits

Developed by SymphonyVR, with initial planning by ChatGPT and AI development assistance from Orchestrator (Argon), Gemini 4 Hydrogen, and Orchestrator (Neon) in Antigravity.

## License

[MIT](LICENSE)
