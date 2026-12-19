# Air Drawing (Python / v1.0)

Local, privacy-first desktop air drawing driven by MediaPipe hand tracking (`num_hands=2`). `app.py` opens in a **unified single-screen `overlay` view** by default (live mirrored camera + floating air-drawing ink + named fingertips for both hands on one screen), with `V` cycling `overlay` → `side-by-side` → `canvas-only`. It supports **Draw (`1`), Photo (`2`), and Record (`3`) modes**, clean video recording into `recordings/` (`R` anytime), clean photo capture into `captured_images/` + clipboard copy (`Thumb + Index` pinch), and **custom finger-pair shortcuts** via `settings.json` / `--configure` (e.g., `Thumb + Pinky` to open any app with `shell=False`). Captured photos and recorded videos **always** use the clean mirrored camera frame with **zero ink, cursor, labels, or HUD**. (`demo.py` remains the single-hand canvas-only cursor demo.)

## Verified Environment

- **OS:** Ubuntu 26.04.1 LTS (Resolute Raccoon), Linux `7.0.0-48-generic` `x86_64`
- **Python:** CPython `3.11.15` (64-bit ELF) at `.venv/` (created with `uv 0.11.8`)
- **Key Packages** (pinned in [`requirements.txt`](requirements.txt), 23 packages total):
  - `mediapipe==1.5.0`
  - `numpy==2.4.6`
  - `pytest==9.2.0`
  - `opencv-contrib-python==5.1.0.95` (single desktop OpenCV build, GUI: `QT5 5.15.19`)
- **Model:** `hand_landmarker.task` (`7,819,105` bytes / `7.45 MiB`, zip containing `hand_detector.tflite` and `hand_landmarks_detector.tflite`)
- **Detected host devices/display:** `/dev/video0`, `/dev/video1`, `DISPLAY=:0`, `WAYLAND_DISPLAY=wayland-0`, `XDG_SESSION_TYPE=wayland`
- **Clipboard utilities on this host:** `wl-copy`, `wl-paste`, `xclip`, and `xsel` are **not installed**. Pinch-to-photo capture works and shows a graceful toast error until a tool is installed (`sudo apt install wl-clipboard` recommended for Wayland, or `xclip` for X11).

> **OpenCV note:** Keep **exactly one** desktop OpenCV package installed (`opencv-python` or `opencv-contrib-python`). Do not install `opencv-python-headless` or `opencv-contrib-python-headless` alongside it, as duplicate or headless builds break `cv2.imshow` / window management.

## Setup

Run all commands inside `helium/`:

```bash
cd /home/dev/Documents/air-drawing-py/helium

# 1. Create an isolated 64-bit Python 3.11 virtual environment
uv venv --python 3.11 .venv

# 2. Install pinned dependencies
uv pip install --python .venv/bin/python -r requirements.txt

# 3. Verify package compatibility (note: uv venv does not install pip by default)
uv pip check --python .venv/bin/python
```

### Model Download

Download the official Google AI Edge float16 Hand Landmarker model into `helium/hand_landmarker.task`:

```bash
curl -L -o hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

- Direct model URL: <https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task>
- MediaPipe Hand Landmarker guide: <https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker>
- MediaPipe Hand Landmarker Python docs: <https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python>

## Usage

### 1. First-run cursor-only demo

```bash
.venv/bin/python demo.py
```

Opens a blank mirrored canvas displaying only the thumb-tip cursor dot (landmark `4`). Press `Q` or `Escape`, or close the window, to exit.

### 2. Full Air Drawing app

```bash
.venv/bin/python app.py
```

Optional CLI flags:

```bash
.venv/bin/python app.py \
  --camera 0 --width 640 --height 480 \
  --view overlay --mode draw \
  --settings settings.json \
  --capture-dir captured_images --recordings-dir recordings
```

Configure custom finger-pair shortcuts interactively without opening the webcam:

```bash
.venv/bin/python app.py --configure
```

- `--camera`: Webcam index (default: `0`).
- `--width`: Requested capture width in pixels (default: `640`).
- `--height`: Requested capture height in pixels (default: `480`).
- `--model`: Optional path to `hand_landmarker.task` (defaults to `helium/hand_landmarker.task`, with cwd fallback).
- `--view`: Display layout — `overlay` (default unified single screen), `side-by-side`, or `canvas-only`.
- `--mode`: Initial mode — `draw`, `photo`, or `record` (defaults to `settings.json`).
- `--settings`: Path to settings JSON file (default: `helium/settings.json`).
- `--open-settings`: Open the in-window clickable Settings panel immediately on launch (default: closed; always accessible via the `[S Settings]` button or `S` key).
- `--configure`: Open the interactive CLI shortcut editor and exit.
- `--capture-dir`: Directory where pinched photos are saved as PNG files (default: `settings.json` / `helium/captured_images`).
- `--recordings-dir`: Directory where clean camera videos are saved (default: `settings.json` / `helium/recordings`).
- `--no-camera-preview`: Start in `canvas-only` view (cycle views anytime with `V`).

### 3. Run tests

```bash
.venv/bin/python -m pytest -v
```

## Controls

Keyboard input is processed on every frame, **even when no hand is visible**:

| Key | Action |
| --- | --- |
| `Space` | Toggle between **MOVE** (initial default) and **DRAW** mode (breaks previous stroke point so strokes never accidentally bridge) |
| `1` / `2` / `3` | Switch active mode directly: **`1` Draw**, **`2` Photo**, **`3` Record** (breaks active stroke when leaving Draw) |
| `M` / `m` | Cycle active mode: `draw` → `photo` → `record` |
| `R` / `r` | Start / stop clean camera video recording anytime (works in any mode; `REC MM:SS` badge on preview only) |
| `C` / `c` | Erase the persistent ink layer and clear the previous stroke point (no cursor mark left behind) |
| `V` / `v` | Cycle display layout: **`overlay`** (unified single screen, default) → **`side-by-side`** → **`canvas-only`** |
| `S` / `s` | Toggle the interactive in-window Settings panel (also clickable via the always-visible `[S Settings]` toolbar button) |
| `Q` / `q` or `Escape` | Exit cleanly (stops any active recording, releases camera/model/canvas/windows) |
| `Window close (X)` | Checked after `imshow` + `waitKey(1)` via `is_window_closed()` (guards `cv2.error` for OpenCV 5.1.0 QT5 `NULL guiReceiver`); exits cleanly |
| `Pinch Thumb + Index` | In `draw`/`photo` modes: clicks a clean mirrored photo (`captured_images/` + clipboard). In `record` mode: toggles clean camera recording on/off. |

## Modes, Clean Recording & Custom Shortcuts

### Unified View vs. Clean Media
- **Default `overlay` view:** `composite_canvas_on_camera()` composites non-black ink pixels onto a copy of the live mirrored camera frame, then adds cursor, finger labels, mode badge, hints, and `REC MM:SS` onto that single screen.
- **Clean output guarantee:** Photos (`save_image()` / `copy_image_to_clipboard()`) and recorded videos (`VideoRecorder.write()`) **always** receive a clean copy of the mirrored camera frame with **zero ink, cursor, labels, or HUD overlays**.

### Clean Video Recording (`helium/recorder.py`)
- Saves to `helium/recordings/` by default (override via `settings.json` or `--recordings-dir`); the folder is created only when recording starts.
- Unique collision-safe timestamped filenames: `rec_YYYYMMDD_HHMMSS_ffffff.mp4` (tries `mp4v` `.mp4` first, falls back cleanly to `XVID` `.avi` if unavailable).
- Toggle anytime with `R` (or via `Thumb + Index` pinch in `record` mode, or a custom shortcut with `action: "toggle_recording"`). Active recordings stop idempotently on exit in `finally`.

### Custom Finger-Pair Shortcuts (`helium/settings.py` & `settings.json`)
- Powered by generalized `FingerPairDetector` (`motion.py`) with edge-triggered hysteresis (`32 px` pinch / `48 px` release) and cooldown (`1.5 s` default `gesture_cooldown_s`).
- Default [`settings.json`](settings.json) ships with a ready-to-customize placeholder for **`Thumb + Pinky` → `open_app`** (`enabled: false`, `command: []`).
- Supported actions: `capture_photo`, `toggle_recording`, `cycle_mode`, `clear_canvas`, `open_app`.
- **Safe app launcher (`launch_app()`):** Strictly uses `shell=False` (`shlex.split`, executable check via `PATH` or file path, detached via `start_new_session=True`, `DEVNULL` stdio).
- Edit `helium/settings.json` directly, use the **in-window Settings panel** inside `app.py` (click `[S Settings]` or press `S`, or launch with `--open-settings`), or run `.venv/bin/python app.py --configure`.

### In-Window Settings Panel (`helium/settings_ui.py`)
Pure OpenCV overlay (zero extra GUI dependencies such as `tkinter`) rendered onto the **display preview copy only** right before `cv2.imshow` — never leaks into `ink_layer`, captured photos, clipboard copies, or recorded videos.

- **Always-visible clickable toolbar:** `[1 Draw]`, `[2 Photo]`, `[3 Rec]`, `[V]`, and `[S Settings]` along the lower-right edge of the window.
- **Interactive modal panel (`is_open=True`):**
  - Clickable **Mode** (`Draw`, `Photo`, `Record`) and **View** (`Overlay`, `Side`, `Canvas`) selectors.
  - Shortcut selector (`<` / `>`) with **`ON` / `OFF`** toggle, distinct **Finger A / Finger B** cyclers, and **Action** cycler.
  - **Inline Command input box:** Click to type an app command directly inside the window (`|` cursor). While typing, **all app hotkeys are swallowed** (`q`, `c`, `r`, `v`, `Space`, `1`/`2`/`3` type normally). `Backspace` deletes, `Esc` cancels editing without quitting, and `Enter` parses via `shlex.split`, auto-enables `open_app` when non-empty, saves to `settings.json`, and hot-reloads immediately (unclosed quotes show an error toast and keep edit mode open).
  - **`Save & Apply`** writes `settings.json` and immediately hot-reloads pinch thresholds and enabled custom shortcut detectors with zero restart. `Close [S]` closes the panel.

## Pinch-to-Photo Capture & Clipboard

Pinching `Thumb` (landmark `4`) and `Index` (landmark `8`) together on either detected hand captures a **clean copy** of the mirrored camera frame (no labels, dots, or canvas ink), saves it locally via `save_image()` in [`clipboard.py`](clipboard.py), and pipes the exact same PNG bytes into the system clipboard (no extra temp files).

- **Local photo storage (`captured_images/`):**
  - Default directory: `DEFAULT_CAPTURE_DIR = helium/captured_images` (override with `--capture-dir`).
  - Directory is created only after valid PNG encoding (`mkdir(parents=True, exist_ok=True)`).
  - Atomic unique filenames via `open(..., "xb")`: `photo_YYYYMMDD_HHMMSS_ffffff[_sanitized_hand].png` (appends `_2`, `_3`, ... on collision). Handles Unicode paths cleanly via `Path`.
  - **Scope note:** Saving pinched photos to `captured_images/` explicitly overrides the original v1.0 "no files saved to disk" requirement per user request. No video recordings, un-pinched frames, or motion logs are written to disk.
- **Gesture detector (`PinchDetector` in `motion.py`):**
  - Pinch threshold: `32.0 px` (closest valid Thumb–Index pair across all detected hands latches and triggers once)
  - Release threshold (hysteresis): `48.0 px` (or hand loss resets the latch so holding a pinch never double-fires)
  - Cooldown: `1.0 s` between captures
- **Visual feedback (`CaptureState` in `app.py`):**
  - Subtle connector line drawn between `Thumb` and `Index` on the camera preview copy while pinched
  - Brief white shutter flash (`0.15 s`) blended onto the preview copy only (source frame and `ink_layer` stay untouched)
  - `last_saved_path` recorded on save success; status toast (`2.0 s`) covers all four save/copy outcomes:
    - Saved + copied: `"Saved <name> & copied!"` (green)
    - Saved + clipboard failed/unavailable: `"Saved <name> (copy failed)"` (green — photo is safely saved)
    - Save failed + copied: `"Copied! (save failed: <err>)"` (red)
    - Save failed + copy failed: `"Photo failed: <save_err>; <copy_err>"` (red)
- **Linux clipboard requirement:**
  - On Wayland (`WAYLAND_DISPLAY` set), `clipboard.py` prefers `wl-copy --type image/png` (`wl-clipboard`), falling back to `xclip -selection clipboard -t image/png -i`.
  - **Host status:** Neither `wl-clipboard` (`wl-copy`) nor `xclip` is currently installed on this host, so pinching saves the photo to `captured_images/` and displays `"Saved <name> (copy failed)"` until you install one:
    ```bash
    sudo apt install wl-clipboard   # recommended for Wayland (or: sudo apt install xclip)
    ```

## Multi-Hand & Finger Tracking

`app.py` configures `ThumbTracker(num_hands=2)` to track up to two hands simultaneously and label all five fingertips on both the mirrored camera panel and the canvas preview copy (without mutating the persistent `ink_layer`):

| Finger | MediaPipe Landmark | Color (BGR) |
| --- | --- | --- |
| `Thumb` | `4` | `(90, 230, 190)` |
| `Index` | `8` | `(255, 190, 60)` |
| `Middle` | `12` | `(0, 215, 255)` |
| `Ring` | `16` | `(255, 120, 200)` |
| `Pinky` | `20` | `(80, 120, 255)` |

- **Handedness labels (`Left` / `Right`):** Because frames are flipped horizontally once before inference, MediaPipe's `Left`/`Right` labels reflect the **mirrored input** shown to the user. Duplicate labels are disambiguated (e.g., `Left #2`), and missing handedness falls back cleanly to `Hand 1` / `Hand 2`.
- **Summary badge:** When one or more hands are detected, a top-right `Hands: N | Fingers: M` badge is rendered on both preview panes without covering the top-left motion status or center `"Show your thumb"` prompt.
- **Primary drawing hand:** Ink strokes, smoothing (`alpha=0.35`), speed, direction, and `Rel Z` remain anchored to the first detected hand's `Thumb` so drawing behavior stays predictable when both hands are visible.

## Architecture

| File | Responsibility |
| --- | --- |
| [`demo.py`](demo.py) | Minimal first-run cursor-only blank canvas demo (`VIDEO` mode, `num_hands=1`, single horizontal flip, landmark `4` dot, QT5-safe `is_window_closed()` guard after `imshow` + `waitKey(1)`, `finally` cleanup). |
| [`tracker.py`](tracker.py) | `ThumbTracker` wrapping MediaPipe `HandLandmarker` in `VIDEO` mode (default `num_hands=2`, UI-free). Defines `FINGER_TIP_INDICES` (`4, 8, 12, 16, 20`) and frozen `HandDetection`. Shared `_run_detection()` converts `BGR -> RGB` and enforces strictly increasing ms timestamps; `detect_hands()` returns all detected hands with named fingertips and handedness; `detect()` remains backward-compatible returning the primary `Thumb` `(x, y, z)` or `None`. Supports DI (`landmarker` / `landmarker_factory`) and context manager cleanup. |
| [`motion.py`](motion.py) | Pure NumPy/stdlib motion module (no camera, MediaPipe, or OpenCV dependency). Implements exponential smoothing (`alpha=0.35`), edge-clipped pixel mapping, `< 2.0 px` `"still"` threshold, 8-way positive-y-down direction labels, speed in `px/s` (skipped for first point or `dt <= 0`), reset on loss or gap `> 0.2 s`, separate wrist-relative `depth_z`, rolling `FPSTracker`, generalized `FingerPairDetector`, and `PinchDetector` (`Thumb+Index`, `32 px` / `48 px` / `1.0 s`). |
| [`clipboard.py`](clipboard.py) | PNG encoding (`encode_image_png`), memory-only clipboard piping (`copy_image_to_clipboard` via `wl-copy` on Wayland / `xclip` on X11 with timeout/error handling and DI hooks), and atomic timestamped photo saving (`DEFAULT_CAPTURE_DIR = helium/captured_images`, `save_image()`). |
| [`recorder.py`](recorder.py) | Clean camera `VideoRecorder` (`DEFAULT_RECORDINGS_DIR = helium/recordings`, `mp4v` `.mp4` with `XVID` `.avi` fallback, collision-safe unique filenames, auto-resize on resolution change, idempotent `stop()`, DI `writer_factory`). |
| [`settings.py`](settings.py) & [`settings.json`](settings.json) | `AppSettings` & `ShortcutConfig` loader/saver with malformed-JSON fallback, safe `launch_app()` (`shell=False`), and interactive `run_configure_cli()` (`--configure`). Default `settings.json` includes a disabled `Thumb+Pinky` `open_app` entry. |
| [`settings_ui.py`](settings_ui.py) | Pure OpenCV `SettingsPanel` & `ButtonRect` hit-testing (no extra GUI deps). Always renders clickable `[1 Draw] [2 Photo] [3 Rec] [V] [S Settings]` toolbar and optional modal Settings panel (mode/view, shortcut `ON/OFF`, distinct Finger A/B, Action, inline Command typing with `Enter`/`Backspace`/`Esc` swallowing hotkeys, `Save & Apply` live save & reload) on the display copy only. |
| [`canvas.py`](canvas.py) | `AirCanvas` holding a persistent black `uint8` BGR ink layer, `FINGER_COLORS_BGR`, duck-typed `draw_finger_overlays()`, and `composite_canvas_on_camera()`. Supports unified overlay previews via `render_preview(..., detected_hands=..., background_bgr=...)` without mutating `ink_layer` or source camera frames. |
| [`app.py`](app.py) | Owns the webcam loop (`ThumbTracker(num_hands=2)`), `ViewState` (`overlay`/`side-by-side`/`canvas-only`, `draw`/`photo`/`record`), `CaptureState` (flash + toast + `last_saved_path` + pinch connector), `SettingsPanel` mouse/key wiring & `_reload_detectors()` live hot-reload, `build_shortcut_detectors()`, `compose_preview()`, `handle_key()`, `process_frame()`, `process_frame_with_camera()` (clean photos & recordings), QT5-safe `is_window_closed()`, `cleanup_resources()` (stops recorder in `finally`), and CLI flags (`--view`, `--mode`, `--settings`, `--open-settings`, `--configure`, `--capture-dir`, `--recordings-dir`, `--no-camera-preview`). |
| [`tests/`](tests/) | 34 pytest unit and integration tests across `test_motion.py` (12), `test_canvas.py` (6), and `test_app.py` (16) with `conftest.py`. |

## Privacy & Local-Only Scope

- **Camera preview scope:** `app.py` defaults to unified single-screen `overlay` view in memory (cycle `overlay` → `side-by-side` → `canvas-only` with `V` or `--view`). Source camera frames and `ink_layer` remain unmutated. `demo.py` remains canvas-only.
- **Disk persistence (updated per user request):** Only user-triggered photos (`captured_images/` / `--capture-dir`) and recordings (`recordings/` / `--recordings-dir`), plus `settings.json`, are written locally. Un-pinched frames when idle, CSVs, and motion logs are never written to disk. Clipboard copying itself remains memory-only (piped via stdin).
- **Memory-only cleanup:** On exit (`finally`), `cleanup_resources()` stops any active `VideoRecorder`, releases the webcam, closes the MediaPipe `HandLandmarker`, resets `PinchDetector` and shortcut detectors, zeros and discards the ink array (`canvas.discard()`), resets motion history (`motion.reset()`), and safely calls `cv2.destroyAllWindows()` (guarded against `cv2.error`).
- **Relative depth disclaimer:** `Rel Z` is MediaPipe's estimated depth relative to the wrist. It is displayed only when available and is **not** calibrated to centimeters or used for surface/contact detection.

## Measured Verification Results

- **Dependency check (`uv pip check --python .venv/bin/python`):** `Checked 23 packages` — all compatible.
- **OpenCV check:** Exactly one desktop build installed (`opencv-contrib-python==5.1.0.95`, `GUI: QT5 5.15.19`). `requirements.txt` matches `uv pip freeze` exactly.
- **Model load & inference smoke check:** `ThumbTracker()` (`num_hands=2`) loaded `helium/hand_landmarker.task` in `VIDEO` mode and ran `detect_hands()` on a blank `480×640` BGR frame cleanly (returned `[]`, strictly increasing `last_timestamp_ms`).
- **Module imports:** `demo`, `tracker`, `motion`, `clipboard`, `recorder`, `settings`, `settings_ui`, `canvas`, and `app` all import cleanly in `.venv`.
- **Automated tests (`.venv/bin/python -m pytest -v`):**
  - `34 passed in 0.60s` (independent verifier run; tester run: `34 passed in 0.70s`).
  - Coverage includes zero movement, exact `100.0 px/s` brief example, `alpha=0.35` smoothing, edge clipping, `None` and `> 200 ms` gap resets, `dt <= 0` speed skipping, `< 2 px` `"still"` threshold and positive-y-down directions, separate `depth_z`, `FPSTracker`, `PinchDetector` and `FingerPairDetector` (`Thumb+Pinky`) hysteresis/cooldown/closest-hand selection, stroke separation, `clear()`, non-mutating `render_preview()`, `composite_canvas_on_camera()` and overlay preview, resolution changes, `ThumbTracker` BGR→RGB and strictly increasing timestamps, key handling without a hand (`Space`, `C`/`c`, `1`/`2`/`3`, `M`/`m`, `R`/`r`, `V`/`v`, `S`/`s`, `Q`/`q`/`Escape`), cleanup/discard, privacy check, 3-way `V` view cycle, single-mirror `process_frame_with_camera()`, two-hand / 5-finger `detect_hands()` and dual-pane overlays, memory-only PNG clipboard helper, `save_image()` atomic unique naming and all 4 toast branches, QT5 `NULL guiReceiver` guard & call-order regression test, `settings.py` load/save/fallback and `shell=False` `launch_app()`, `VideoRecorder` `mp4v`→`XVID` fallback with clean mirrored video frames, and `SettingsPanel` click hit-testing/distinct Finger A-B/Action cycling/inline command editing with hotkey swallowing/unclosed-quote handling/`Save & Apply` live hot-reload.
- **Directory hygiene:** `helium/captured_images/` is empty, `helium/recordings/` is not created until recording starts, and no stray image, video, CSV, JSON, or log files were created.

## Untested / Manual Checks Remaining

The following checks require a live user, physical webcam, and interactive display session and have **not** been executed in this automated run:

1. **Live webcam unified `overlay` FPS & legibility:** Run `app.py` with both hands in front of `/dev/video0` to verify single-screen ink-over-camera clarity, mirrored `Left`/`Right` labels, overlapping 10-finger readability, and sustained FPS (`>= 15 fps` 60-second benchmark with `num_hands=2`).
2. **Interactive GUI window controls:** Confirm `Space`, `1`/`2`/`3`, `M`, `R`, `C`, `V` (3-way cycle), `S`, `Q`/`Escape`, and clicking the QT5 window close (`X`) button work smoothly with and without a hand visible.
3. **Real `mp4v`/`XVID` video playback:** Record a short clip with `R` (or pinch in `record` mode), verify it lands cleanly in `helium/recordings/` with zero ink/HUD overlays, and play it back in a local video player.
4. **Live QT5 in-window Settings panel, mouse/keyboard & `Thumb + Pinky` launch:** Click `[S Settings]` (or press `S`), test clicking toolbar/panel controls with a real mouse, type a command inline with real keyboard events (verifying `q`/`c`/`r`/`v` type normally without firing hotkeys), click `Save & Apply`, and verify live hot-reloaded `Thumb + Pinky` app launching (also test interactive `--configure` terminal prompts).
5. **Front-vs-side view 20-second coverage comparison:** Perform two 20-second thumb-tracking passes (front-facing vs side-angle) and compare tracking retention / dropout frequency.
6. **Live pinch capture to `captured_images/` & real clipboard paste:** Test pinching `Thumb + Index` in `draw`/`photo` mode to verify PNG output in `helium/captured_images/`, and install `wl-clipboard` (recommended on Wayland) or `xclip` to verify pasting into another app (neither `wl-copy` nor `xclip` is installed on this host).
