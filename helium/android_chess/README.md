# Android Chess Helper (Kotlin + Python Backend)

Native Android 14/15 (API 26–35) Kotlin companion app that runs in the background, captures either **Screen Recording (`MediaProjection`)** or **Camera Capture (`CameraX`)**, sends frames to the local Python backend [`../chess_server.py`](../chess_server.py), and displays live best-move suggestions in a draggable **floating popup overlay** (`TYPE_APPLICATION_OVERLAY`).

> **Important disclosure:** Java/JDK, Gradle, and the Android SDK are **not installed** on the Linux build host where this project was created. APK compilation, lint, and on-device testing were **not** executed here — open this folder in Android Studio to sync Gradle, build the APK, and run on an emulator or physical phone.

> **Fair-play notice:** Intended strictly for **offline/local analysis, learning, and puzzles**. Do not use engine assistance during rated online games or against live opponents where it is prohibited.

## Project Structure

```text
helium/android_chess/
├── settings.gradle.kts
├── build.gradle.kts
├── gradle.properties
├── app/
│   ├── build.gradle.kts
│   ├── proguard-rules.pro
│   └── src/main/
│       ├── AndroidManifest.xml
│       ├── java/com/helium/chessassistant/
│       │   ├── Models.kt
│       │   ├── SettingsStore.kt
│       │   ├── ChessAnalysisClient.kt
│       │   ├── ScreenCaptureManager.kt
│       │   ├── CameraCaptureManager.kt
│       │   ├── FloatingMoveOverlay.kt
│       │   ├── ChessForegroundService.kt
│       │   └── MainActivity.kt
│       └── res/
│           ├── drawable/popup_bg.xml
│           ├── layout/activity_main.xml
│           ├── layout/overlay_move_popup.xml
│           ├── values/strings.xml
│           └── values/themes.xml
└── README.md
```

## 1. Start the Local Python Backend

From `helium/` on your computer:

```bash
# Localhost (emulator or USB adb reverse)
.venv/bin/python chess_server.py --host 127.0.0.1 --port 8765

# Or over Wi-Fi LAN (recommended: set an auth token!)
.venv/bin/python chess_server.py --host 0.0.0.0 --port 8765 --token YOUR_SECRET
```

Optional flags: `--stockfish /path/to/stockfish`, `--depth 3`, `--time-limit 0.4`, `--color {white,black}`, `--token` (or env `CHESS_SERVER_TOKEN`).

If `stockfish` is not installed, `chess_server.py` automatically falls back to the built-in `AlphaBetaEngine`.

## 2. Connect Your Phone or Emulator

| Setup | Server URL in App |
| --- | --- |
| **Android Emulator** | `http://10.0.2.2:8765` (default) |
| **USB Phone (`adb reverse`)** | Run `adb reverse tcp:8765 tcp:8765`, then use `http://127.0.0.1:8765` |
| **Same Wi-Fi LAN** | `http://<YOUR_PC_LAN_IP>:8765` (start server with `--host 0.0.0.0 --token ...`) |

`android:usesCleartextTraffic="true"` is enabled in `AndroidManifest.xml` so local `http://` dev servers work cleanly on Android 9+.

## 3. Open & Build in Android Studio

1. Open `/home/dev/Documents/air-drawing-py/helium/android_chess/` in **Android Studio** (Koala / Ladybug or newer with JDK 17 and Android SDK 35).
2. Let Android Studio sync Gradle (targets `compileSdk = 35`, `targetSdk = 35`, `minSdk = 26`).
3. Build via **Build → Build Bundle(s) / APK(s) → Build APK(s)** (or run `./gradlew assembleDebug` after generating a Gradle wrapper if needed).
4. Install on an emulator or Android 8.0+ device.

## 4. Android 14/15 Permissions & Background Flow

1. **Floating Overlay (`SYSTEM_ALERT_WINDOW`):** Tap **Grant Floating Overlay Permission** to allow the draggable best-move popup to float over other apps.
2. **Notifications (`POST_NOTIFICATIONS` on Android 13+):** Prompted automatically when starting the foreground service so the persistent status/Stop notification appears.
3. **Input Source (exact 2 options):**
   - **Screen Capture (Background):** Prompts Android's `MediaProjection` consent dialog. Registers `MediaProjection.Callback` **before** calling `createVirtualDisplay()` (required on Android 14+) and starts the foreground service with `FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION`.
   - **Camera Capture (Background):** Prompts `CAMERA` permission, binds CameraX `ImageAnalysis` (`STRATEGY_KEEP_ONLY_LATEST`) to the `LifecycleService`, and starts the foreground service with `FOREGROUND_SERVICE_TYPE_CAMERA`.
4. Tap **Test Server** to verify `/health`, then **Start Background Analysis**. Use **Undo**, **Reset**, or **✕** directly on the floating popup, or **Stop** from the app/notification.

## API Contract (`helium/chess_server.py`)

- `GET /health` → `{ok, engine_name, fen, turn, player_color, last_move_san, suggestion}`
- `POST /frame` → `{image_base64, perspective, player_color, auto_analyze}` → `{ok, move_detected, last_move_san, fen, turn, engine_name, suggestion, error}`
- `POST /analyze_fen` → `{fen}` → `{ok, fen, turn, engine_name, suggestion}`
- `POST /reset` → `{fen?, perspective?, player_color?}`
- `POST /undo` → `{}`
- Optional header: `Authorization: Bearer <token>` when a token is configured.
