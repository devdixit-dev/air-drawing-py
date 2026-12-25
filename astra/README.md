# Astra

## Offline phone version

See the [phone setup guide](phone/README.md) for Android and iPhone.
Both [the Android APK](phone/AstraChess.apk) and [the self-contained HTML
file](phone/AstraChess.html) include all three saved games and 91 example
positions. Stockfish 17.1 Lite runs locally. The mobile app supports a
touch board, FEN or move input, replay and optional camera tracking.
The desktop screen recorder and floating window are desktop features.

### Rebuild the local phone files

Run `.venv/bin/python build_mobile.py` in this folder after adding new PGNs
or changing the mobile files. This refreshes the game data and portable
HTML. Use `android/build.sh` afterward to create an updated APK. The script
expects Java 21, zip, Android SDK platform 35 and Build Tools 35.0.0.
Set `JAVA_HOME` and `ANDROID_HOME` to your local tools. For a different
SDK layout, set `ANDROID_JAR` and `BUILD_TOOLS` as well.

Keep the private signing key and its password in `.android-local/` backed
up locally for updates. Do not share that directory. Only the portable
HTML is included as an Android asset. The chess libraries and their
licenses are in `mobile/vendor/` and `mobile/NOTICE.txt`.

Run `node tests/phone_check.cjs` with Playwright, Chromium and WebKit
installed. The tests run the local file without network access. Set
`CHROME_BIN` to use a local Chrome executable. Tests cover replay,
book matches, offline engine responses, move entry, undo, promotion,
mate, small viewports and simulated camera input. Device-specific
WebView permissions and real phone camera accuracy still need testing.

## Chess coach

From the `astra` folder, start the coach directly with

```sh
.venv/bin/python app.py --chess
```

Alternatively, in air drawing, stop any recording and press **S**. Choose the
source and click **Open chess**. This exits drawing and releases its camera.

### Try a move without capture

Enter moves separated by spaces, such as `e4 c5` or `e2e4 g8f6`, or paste a
FEN. Click **Suggest move**. Astra analyzes the side to move, regardless of
the **I play** setting. Leave the input blank for White's first move. This
button does not open the camera, record the desktop or play a move.

Both the preview and live popup show a recommendation, a short explanation
when available, and a possible continuation when the engine provides one.
The opponent can choose a different reply.

### How the saved games help

When game settings open, Astra reads the main lines of local standard chess
PGNs in `chess_results/`. It indexes moves by the winning side, skipping
duplicates, draws and unfinished games. A match requires the same pieces,
turn, castling rights and legal en passant options. The three included games
provide 91 distinct examples, all for White. New positions and Black's turns
still get a fresh Stockfish search.

In a matching position, Astra compares up to two Stockfish lines. It may
favor a previous winning move within 0.10 pawn of the top score if its
evaluation is nonnegative and it avoids an immediate or claimable draw.
For a forced mate it only favors a matching win with the same mate distance.
When the recommendation differs, Astra labels the historical move separately.
This uses local examples and leaves Stockfish's trained weights unchanged.

| Saved game | Lesson to try |
| --- | --- |
| [Martin](chess_results/martin-checkmate.pgn) | Enter `e4 Nf6`. White's e5 attacks the knight on f6, gaining space with tempo. |
| [Vishy](chess_results/vishy-checkmate.pgn) | On move 30, Nh6+ vacated f5 and opened the g4 bishop's attack on the rook on c8. White took it after the king moved. |
| [Maximum](chess_results/maximum-checkmate.pgn) | Enter `4k3/3p2Q1/4pB2/p6p/Pp6/1P6/3K1P1P/8 w - - 0 35`. In the game, Qe7# worked because the bishop on f6 protected the queen. |

### Follow a live game

1. Choose **Screen recording** or **Camera**, your playing color and the
   color at the bottom of the image. For a new game, leave the moves field
   empty and set up the coach before White moves. For an existing game,
   enter the moves so far or paste the current position in Forsyth–Edwards
   Notation (FEN), including whose turn it is.
2. Click **Set up board**. For screen recording, select the game window in
   the desktop picker. Recording starts on sharing and saves a silent WebM
   in `screen_recordings/`. Chess mode requests a hidden pointer so it
   won't obscure pieces. Sharing an entire monitor includes other visible
   windows and the popup. Keep the popup away from the board. For camera
   input, mount the camera above the board with even lighting and all squares
   in view. The unmirrored camera frames stay in memory. To select another
   camera, add `--camera 1` to the launch command.
3. Screen mode tries to locate the board automatically. Check the grid in
   the still preview. If the grid is incorrect, choose **Reset corners**.
   For a missing grid or a camera board, click the outer corners of the
   playable squares clockwise from the top left. **Refresh** takes another
   preview.
4. Click **Start analysis**. The floating window shows Stockfish's suggested
   move on your turn, with the piece and starting and ending squares. It waits
   while the opponent plays. Make each move yourself. **Stop** ends capture
   and returns to settings.

Astra tracks one legal move at a time by comparing the squares that change.
In screen mode, **Checking...** normally clears when the piece lands. During
castling, Astra waits for both the king and rook. If **Check board** appears,
finish the move, keep the board fixed and move your hand or pointer clear.
Tracking continues automatically. Compare **Last move** with the move list.
If the list is one move ahead, enter just that move in **Correct position**.
For example, if Astra shows White's `hxg5` and Black has replied `b4`, enter
`b4`. Astra cannot identify an arbitrary starting position from an image.
If moves were missed, select **Correct position** and enter moves such as
`e4 e5`, a promotion such as `a7a8q`, or the current FEN. Use `undo` to
remove the last tracked move or `sync` to refresh the image when the tracked
position is already correct. Recalibrate after resizing or rotating the board.

Use the coach for practice or games where engine assistance is allowed.
Stockfish searches locally for about 0.65 seconds per suggestion. It cannot
guarantee a win. Glare, obstructions and fast moves may cause tracking errors.
Your input and color choices are stored in `chess_settings.json`.

## Air drawing

Draw directly over one mirrored webcam view. The dot follows your thumb.
Show one or both hands to see **Thumb, Index, Middle, Ring and Pinky** labels.
Use the toolbar under the video or the keyboard shortcuts below.

### Run

From this folder on the configured Ubuntu desktop, run the following command.

```sh
.venv/bin/python app.py
```

If the wrong camera opens, quit and try `--camera 1`. Check camera permissions
and close competing webcam apps if the camera is unavailable.

| Action | Key | Default pinch |
| --- | --- | --- |
| Save and copy a clean camera photo | P | Thumb + index |
| Start or stop screen recording | R | Thumb + middle |
| Configure gestures and applications | S | — |
| Switch between Move and Draw | Space | — |
| Clear the current drawing | C | — |
| Show or hide the camera background | V | — |
| Quit and release the camera | Q or Escape | — |

**Draw mode** disables photos, screen recording and application shortcuts.
The Photo and Record buttons are dimmed, and P and R are inactive. Drawing
shortcuts, Clear and Settings remain available. Press **Space** or click
**Move** to use capture controls again. If you were pinching while drawing,
release your fingers before making a new pinch.

### Set a gesture to open an app

1. Click **Settings** or press **S**. Gestures pause while the dialog is open.
2. In the **Thumb + Pinky** row, pick an installed application from the list.
   **Browse** also accepts a runnable file such as an AppImage.
3. Click **Save settings**. The mapping takes effect immediately and persists
   in `settings.json` beside `app.py`.
4. Touch your thumb and pinky together for about 0.35 seconds on either hand.
   Separate your thumb from the fingers before repeating the gesture.

Each of the four pinches can open an app, capture a photo, toggle screen
recording, toggle drawing, clear the drawing or do nothing. Ring and pinky
start unassigned. **Restore defaults** resets the selections when you save.
Choose only apps you intend to start with a gesture.

### Record a screen or window

Click **Record**, press **R**, or hold thumb + middle together for about
0.35 seconds. Choose a window or monitor in the desktop sharing dialog.
Recording starts when the **REC** timer appears. Click **Stop**, press **R**
with Astra focused, or repeat the pinch to finish. Wait for **Recording saved**.
The silent WebM file is stored in `screen_recordings/`. Each run has a new
filename. Quitting Astra also finishes an active recording.

Astra hides its ink, cursor and finger labels and suspends drawing while the
picker is open and while recording. Your drawing returns afterward. A monitor
recording includes everything visible on that monitor, including Astra's
camera feed and toolbar if visible. Minimize Astra or select just the target
window to keep Astra out of the video. Pressing **V** hides the camera image
while leaving hand tracking active.

### Pinch to save and copy a photo

Touch the tip of your thumb to the tip of your index finger on either hand.
Hold them together for about 0.1 seconds, until **Saved and copied** appears.
Each capture creates a new, timestamped PNG in `captured_images/` beside
`app.py`. Astra creates the folder if needed and keeps earlier photos.
Paste the image into an app that accepts images with **Ctrl+V** (or **Cmd+V**
on macOS). Spread your thumb and index finger apart briefly before the next
shot. Holding a pinch or pinching both hands together takes one photo.

The photo is the full mirrored camera frame without labels, ink or controls.
The gesture works in Move mode, including when **V** hides the
preview. It requires a tracked hand with both fingertips in view. The camera
estimates contact from how close the tips look, so fingers that overlap on
screen can also trigger a photo.

Photos remain on disk after you quit or clear the drawing. Copying replaces
the system clipboard contents.
The clipboard or clipboard history may retain the image after you quit.
If copying fails, the saved PNG is still available. If saving fails, you can
still paste the clipboard image. The on-screen message reports both results.

### Drawing with both hands in view

The large ring marks the thumb that controls the drawing. Show your preferred
hand first. If both hands appear together, Astra starts with the right thumb.
Adding a second hand keeps the first one in control. When the active hand
leaves and the other stays visible, the cursor switches to it and starts a
separate stroke. To choose again, lower both hands and raise one first.
The cursor is smoothed, so it can lag slightly behind the raw fingertip dot.

### Drawing into a corner

In **Draw** mode the pen moves a little farther than your thumb near the
edges. It reaches the left and right borders with about 5% of the frame to
spare, the top with 6% and the bottom with 14%. Watch the ring and keep the
rounded tip visible. You can finish a stroke before your hand leaves the
camera view. The center, Move mode, fingertip labels, pinch detection and
saved camera images keep their original coordinates.

If the hand model loses the palm near a side or bottom edge, Astra can also
estimate a partially cropped upright thumb. A fully hidden fingertip cannot
be tracked reliably. If the ring disappears, move back into view and keep
the thumb separate from nearby objects.

For the clearest labels, spread your fingers and leave space between hands.
MediaPipe can estimate positions for folded and hidden fingers, so the tip
count does not measure how many fingers are raised. Handedness can also be
uncertain when hands overlap. If both hands get the same label, Astra adds
numbers to distinguish them.

Closing the window also exits. If the hand disappears, the cursor vanishes and
**Show your thumb** appears. Tracking resumes at the next detected point.
A gap over 200 ms also starts a fresh stroke. If the camera changes resolution,
the canvas resets to match it.

### When only your thumb is visible

If the camera crops out the palm, hold one thumb upright with its base near the
bottom of the preview. Keep the rounded tip and both sides visible against a
contrasting background. The fallback runs automatically when MediaPipe misses
the hand. **Tip estimate** means Astra is using the shape and color of the
visible tip. It has no wrist reference, so the app hides depth. Switching
between detectors starts a new stroke to prevent accidental connecting lines.

This estimate can miss under uneven lighting or mistake another finger or
similarly colored object for a thumb. If the ring disappears or follows the
wrong object, move farther from the camera until your palm and wrist appear.
The fallback estimates only one thumb. It cannot name the other fingers.

The header shows direction, speed in canvas pixels per second, wrist-relative
depth (`z`) and processed frames per second. A more negative depth means the
thumb is estimated to be closer to the camera relative to the wrist. It has no
physical distance unit. Motion uses a smoothing weight of 0.35. Movement under
two pixels per frame is labelled **Still**. Speed and direction appear after
two consecutive valid points.

## Fresh setup

Use 64-bit Python 3.11, a graphical Ubuntu desktop and a webcam. The settings
dialog and recorder use the desktop's `/usr/bin/python3` with PyGObject, GTK 3
and GStreamer 1.0. Recording uses the [desktop ScreenCast portal](https://flatpak.github.io/xdg-desktop-portal/docs/doc-org.freedesktop.portal.ScreenCast.html),
PipeWire and the GStreamer VP8 and WebM plug-ins. Installed app shortcuts use
`gtk-launch`. These system components are present on the configured machine.
For a fresh Ubuntu setup, install the desktop's portal backend along with
`python3-gi`, `gir1.2-gtk-3.0`, `libgtk-3-bin`, `gir1.2-gstreamer-1.0`,
`gstreamer1.0-pipewire` and `gstreamer1.0-plugins-good`.

Run these commands in this directory to set up the Python environment.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python app.py
```

The dependency list pins the tested Linux environment. Keep only one desktop
OpenCV package installed.

Chess mode also needs a Python build with Tkinter and a local Stockfish
executable. The configured machine has Stockfish in the ignored virtual
environment. To install it locally on a fresh Ubuntu checkout with the
Ubuntu repositories enabled, run these commands from `astra`.

```sh
mkdir -p .venv/stockfish
(cd .venv/stockfish && apt download stockfish && dpkg-deb -x stockfish_*.deb .)
```

You can also set `ASTRA_STOCKFISH` to the absolute path of an existing engine
executable. Astra also checks the shell search path and `/usr/games/stockfish`.

The pretrained [Google MediaPipe Hand Landmarker model](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task)
is included as `hand_landmarker.task` beside `tracker.py`. If missing, download it
from that link and keep the filename unchanged. The app loads it locally and
needs no network connection after setup.

The live preview stays local. MediaPipe tracks up to two hands using fingertip
landmarks 4, 8, 12, 16 and 20 on each. Move both hands
out of view to test recovery. The reported tracking percentage includes both
MediaPipe and silhouette estimates.
The app keeps drawing and motion state in memory and prints aggregate
performance and detection counts on exit. Only photo captures are copied to
the system clipboard. On Linux a separate clipboard process can keep the
photo available after exit without keeping the camera open.

## Verification

With the environment activated, run `python -m pytest -q`. The suite runs
without a webcam or display. It uses synthetic coordinates and camera input,
plus real local inference on blank frames. The chess mate test uses Stockfish.

Tested on Ubuntu 26.04.1 LTS, x86-64, Python 3.11.15, MediaPipe 1.5.0 and
OpenCV 5.1.0. The app requests 640 × 480 and uses the actual frame dimensions.

| Check | Result |
| --- | --- |
| Automated tests | 76 passed, including 42 chess cases covering board detection, held and cancelled drags, castling, highlight changes, checkmate badges, camera noise, manual correction, engine output and saved games |
| Desktop tracking | Replayed two recorded boards at 8, 10 and 12 samples per second with three timing offsets. All 18 runs reached the expected position. The popup returned to White's turn after 12...b4. |
| Live Chess.com bot game | White won against Martin (250) with 17. Qxh7#. See the [result screenshot](chess_results/martin-checkmate.png) and [PGN](chess_results/martin-checkmate.pgn). |
| Popup replay | Located the board on the recorded desktop and tracked the first 27 half-moves from captured frames. The full 33 half-moves were also tested with generated frames. |
| Chess popup and recording | Tracked five moves on a virtual display and decoded the WebM. Tested the popup with generated boards and the local engine. |
| Chess camera simulation | Followed 15 moves with simulated perspective and vibration, including captures and castling |
| Corner drawing | The [MediaPipe thumbs-up sample](https://storage.googleapis.com/mediapipe-assets/thumb_up.jpg) translated toward each corner produced ink on all four corner pixels of a 640 × 480 canvas in a virtual window |
| Screen recording | Decoded a moving virtual desktop capture and a private PipeWire test stream using a simulated portal |
| Settings | Saved and reloaded a pinky shortcut and launched a test executable once during a held pinch |
| Photo clipboard on a virtual Linux display | One simulated pinch across nine frames produced one copy. A separate GTK app pasted the exact mirrored image after Astra exited. |
| Two-hand inference | The local model located all ten tips on the [MediaPipe two-hand sample](https://storage.googleapis.com/mediapipe-assets/right_hands.jpg) and a mirrored pair made from one of its hands |
| OpenCV window on a virtual display | Space started drawing, C cleared the ink and Q exited with simulated motion |
| Integrated webcam before preview was added | 984 processed frames in 60.06 s, averaging 16.4 fps against a 15 fps target |
| Camera release | The device reopened immediately after the timed run |
| Hand detection | 33 of 984 frames (3.4%). Hand presence was uncontrolled, so this does not measure accuracy. |

To repeat the timing check, run `python app.py --seconds 60`. Timing includes
capture, inference, drawing and display after model and camera initialization.

For the live bot game, a temporary test driver used a GNOME screen and pointer
session to play the coach's suggestions. Tracking was corrected during the
game when highlights interfered. The site's result and an independent PGN
replay confirmed the final move. The regular coach provides suggestions only.

**Untested** — chess with a physical board and camera, live pinches, two-hand and cropped-thumb tracking, corner accuracy with a live webcam, controlled front and side views, real-hand drawing accuracy,
and platforms other than the tested Linux desktop. To compare views, run
`python app.py --seconds 20` twice. Draw the same large circle with the palm
facing the camera, then partly sideways, keeping lighting and distance fixed.
Compare the reported detection percentages and inspect the two shapes before
the windows close. Camera perspective can flatten the circle.
