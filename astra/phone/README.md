# Astra Chess offline

Transfer just the file for your phone over USB or another local connection.
The three complete games and 91 positions are already inside both files.
No server, account or connection to your computer is required while playing.

## Android

1. Copy **AstraChess.apk** to the phone and open it in Files. Choose Install
   or Update. Version 1.1 can replace the earlier local build.
   This is a locally signed package for Android 8 or newer. Use a current
   Android System WebView. If prompted, [allow installation from your file manager](https://support.google.com/pixelphone/answer/7391672?hl=en)
   for this install and turn that permission off afterward.
2. Open **Astra Chess**. Camera permission is optional. The package has
   no Android Internet permission.
3. If your device blocks APK installation, the HTML file is also an option
   in a browser or viewer with local JavaScript, Web Workers and WebAssembly.

## iPhone

1. Save **AstraChess.html** under **On My iPhone**. Keep the .html extension.
2. Open it with a local HTML viewer that runs JavaScript, Web Workers and
   WebAssembly. [Local HTML Viewer](https://apps.apple.com/us/app/local-html-viewer/id6764436673)
   supports local JavaScript files via the Share menu. The viewer may need a
   one-time App Store download. Specific viewer compatibility is unverified.
3. If you see a static preview, use the file's Share menu to open it in the
   viewer. If you see **Engine unavailable**, the viewer may restrict worker
   scripts or WebAssembly. Use a different compatible viewer. Camera support
   depends on the viewer and operating system.

This file is a self-contained web app. There is no signed iOS installation
package or hosted site.

## First offline check

Switch on airplane mode, close the app, then reopen it. Wait for **Offline
ready** and a suggested move. Tap **Enter moves or FEN**, enter `e4 c5` and
choose **Analyze position**. The history should mention Maximum or Vishy.
Tap **Games** to replay a win using the arrows. **Play** applies a suggestion
to Astra's board only. Tap the source and destination squares to enter your
own moves. A typed position replaces the current game.

The engine is Stockfish 17.1 Lite. It searches on the phone for about 0.85 s.
The saved positions supply examples and can favor a close alternative. The
desktop uses a larger engine, so its choices can differ. The two devices do
not sync. Position persistence on restart depends on viewer storage.

## Optional camera

Match the physical position in Astra first. Mount the phone above the board.
Tap Camera, grant permission, then mark the playable corners clockwise from
the top left. Check orientation and grid placement. Start tracking, then
allow each move to settle with the board clear.

Astra hides the old suggestion as a piece moves. If **Check board** appears,
clear the view first. Tracking continues automatically when the move is clear.
If the last move in Astra is `hxg5` and Black has already played `b4`, tap
**Correct position**, enter `b4`, and tap **Resume tracking**. Enter multiple
missed moves in order, separated by spaces. Leave the field empty only if
both boards already match. If the phone moved, stop and restart Camera to
mark the corners again.

Switching apps stops capture. The app analyzes camera frames in memory. It does not record another app's screen or draw over it.
Use only for practice or games allowing engine help.
