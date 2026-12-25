package local.astra.chess;

import android.app.*;
import android.content.Intent;
import android.content.res.Configuration;
import android.graphics.PixelFormat;
import android.graphics.Point;
import android.hardware.display.DisplayManager;
import android.hardware.display.VirtualDisplay;
import android.media.Image;
import android.media.ImageReader;
import android.media.projection.MediaProjection;
import android.media.projection.MediaProjectionManager;
import android.os.*;
import android.provider.Settings;
import android.text.InputType;
import android.util.Base64;
import android.view.*;
import android.view.inputmethod.InputMethodManager;
import android.webkit.WebView;
import android.widget.*;

import org.json.JSONObject;

public final class ScreenService extends Service {
    static boolean running;
    private static final String STOP = "local.astra.chess.STOP";
    private static final int PASSIVE = WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private HandlerThread thread;
    private Handler worker;
    private MediaProjection projection;
    private VirtualDisplay display;
    private ImageReader reader;
    private WindowManager windows;
    private WindowManager.LayoutParams layout;
    private LinearLayout panel;
    private WebView web;
    private TextView action;
    private EditText input;
    private boolean attached, ready, started, editing, busy, visible = true;
    private volatile boolean scan;
    private String samples;
    private volatile int generation;

    private final MediaProjection.Callback callback = new MediaProjection.Callback() {
        @Override public void onStop() { stopSelf(); }
        @Override public void onCapturedContentResize(int w, int h) {
            if (display != null) resize(w, h);
        }
        @Override public void onCapturedContentVisibilityChanged(boolean shown) {
            visible = shown;
            if (!shown) {
                samples = null;
                if (started && ready) web.evaluateJavascript("coach.frame(null)", null);
            }
        }
    };

    @Override public IBinder onBind(Intent intent) { return null; }

    @Override public int onStartCommand(Intent intent, int flags, int id) {
        if (intent == null || STOP.equals(intent.getAction())) {
            stopSelf();
            return START_NOT_STICKY;
        }
        if (running) return START_NOT_STICKY;
        running = true;
        try {
            NotificationManager manager = getSystemService(NotificationManager.class);
            manager.createNotificationChannel(new NotificationChannel("screen", "Screen coach",
                    NotificationManager.IMPORTANCE_LOW));
            PendingIntent stop = PendingIntent.getService(this, 0,
                    new Intent(this, ScreenService.class).setAction(STOP), PendingIntent.FLAG_IMMUTABLE);
            startForeground(1, new Notification.Builder(this, "screen")
                    .setSmallIcon(android.R.drawable.ic_menu_view)
                    .setContentTitle("Astra Chess • Screen sharing")
                    .setContentText("Analyzing on this device. Tap to stop sharing.")
                    .setContentIntent(stop).setOngoing(true)
                    .addAction(new Notification.Action.Builder(null, "Stop", stop).build()).build());
            if (!Settings.canDrawOverlays(this)) throw new SecurityException();
            Intent grant = intent.getParcelableExtra("grant");
            projection = getSystemService(MediaProjectionManager.class)
                    .getMediaProjection(Activity.RESULT_OK, grant);
            projection.registerCallback(callback, ui);
            thread = new HandlerThread("Astra board");
            thread.start();
            worker = new Handler(thread.getLooper());
            windows = getSystemService(WindowManager.class);
            overlay(intent.getStringExtra("position"));
            Point bounds = bounds();
            resize(bounds.x, bounds.y);
        } catch (RuntimeException e) {
            failure();
        }
        return START_NOT_STICKY;
    }

    private void failure() {
        Toast.makeText(this, "Screen coach stopped. Check sharing and overlay access.",
                Toast.LENGTH_LONG).show();
        stopSelf();
    }

    private Point bounds() {
        Point point = new Point();
        windows.getDefaultDisplay().getRealSize(point);
        return point;
    }

    @Override public void onConfigurationChanged(Configuration config) {
        super.onConfigurationChanged(config);
        if (!attached) return;
        move(0, 0);
        if (Build.VERSION.SDK_INT < 34 && display != null) {
            Point p = bounds();
            resize(p.x, p.y);
        }
    }

    private void resize(int w, int h) {
        if (w <= 0 || h <= 0 || projection == null) return;
        float scale = Math.min(1f, Math.min(640f / Math.min(w,h), 1600f / Math.max(w,h)));
        int width = Math.max(1, Math.round(w * scale)), height = Math.max(1, Math.round(h * scale));
        if (reader != null && reader.getWidth() == width && reader.getHeight() == height) return;
        try {
            samples = null;
            int token = ++generation;
            ImageReader old = reader;
            reader = ImageReader.newInstance(width, height, PixelFormat.RGBA_8888, 3);
            int density = getResources().getDisplayMetrics().densityDpi;
            if (display == null) {
                display = projection.createVirtualDisplay("Astra board", width, height, density,
                        DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR, reader.getSurface(), null, ui);
                if (display == null) throw new IllegalStateException();
            } else {
                display.resize(width, height, density);
                display.setSurface(reader.getSurface());
            }
            if (old != null) worker.post(old::close);
            capture(reader, token);
        } catch (RuntimeException e) {
            failure();
        }
    }

    private void capture(ImageReader source, int token) {
        BoardReader board = new BoardReader(source.getWidth(), source.getHeight());
        // Acquire at a bounded rate even if the game renders at 120 Hz. Never
        // queue full frames for the main thread or write any frame to disk.
        worker.post(new Runnable() {
            @Override public void run() {
                if (token != generation) return;
                try (Image image = source.acquireLatestImage()) {
                    if (image != null && scan) {
                        Image.Plane plane = image.getPlanes()[0];
                        byte[] crop = board.read(plane.getBuffer(), plane.getRowStride(), plane.getPixelStride());
                        String encoded = crop == null ? null : Base64.encodeToString(crop, Base64.NO_WRAP);
                        ui.post(() -> {
                            if (token == generation && visible) samples = encoded;
                        });
                    }
                } catch (RuntimeException e) {
                    if (token == generation) ui.post(ScreenService.this::failure);
                    return;
                }
                worker.postDelayed(this, scan ? 130 : 300);
            }
        });
    }

    private String sent;
    private final Runnable tick = new Runnable() {
        @Override public void run() {
            if (!attached) return;
            if (!Settings.canDrawOverlays(ScreenService.this)) {
                stopSelf();
                return;
            }
            if (started && ready && !editing && !busy) {
                String next = visible ? samples : null;
                String arg = next == null ? "null" : next.equals(sent) ? "" : "'" + next + "'";
                sent = next;
                busy = true;
                web.evaluateJavascript("coach.frame(" + arg + ")", ignored -> busy = false);
            }
            ui.postDelayed(this, 150);
        }
    };

    private int dp(int value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }

    private TextView control(LinearLayout row, String label, int width) {
        TextView view = new TextView(this);
        view.setText(label);
        view.setGravity(Gravity.CENTER);
        view.setTextSize(14);
        view.setTextColor(0xff76edbe);
        row.addView(view, new LinearLayout.LayoutParams(dp(width), dp(42)));
        return view;
    }

    private void move(int x, int y) {
        Point screen = bounds();
        layout.x = Math.max(0, Math.min(x, screen.x - panel.getWidth()));
        layout.y = Math.max(0, Math.min(y, screen.y - panel.getHeight()));
        windows.updateViewLayout(panel, layout);
    }

    private void overlay(String config) {
        panel = new LinearLayout(this);
        panel.setOrientation(LinearLayout.VERTICAL);
        panel.setBackgroundColor(0xff101c1c);
        LinearLayout row = new LinearLayout(this);
        row.setBackgroundColor(0xff263a39);
        panel.addView(row);
        TextView drag = control(row, "⠿  ASTRA", 108);
        drag.setContentDescription("Drag coach");
        drag.setOnTouchListener(new View.OnTouchListener() {
            float x, y;
            @Override public boolean onTouch(View v, MotionEvent event) {
                if (event.getActionMasked() == MotionEvent.ACTION_DOWN) {
                    x = event.getRawX() - layout.x;
                    y = event.getRawY() - layout.y;
                } else if (event.getActionMasked() == MotionEvent.ACTION_MOVE) {
                    move(Math.round(event.getRawX() - x), Math.round(event.getRawY() - y));
                }
                return true;
            }
        });
        action = control(row, "Loading", 74);
        action.setOnClickListener(v -> {
            if (!ready) return;
            if (!started) {
                started = true;
                action.setText("Fix");
            } else if (editing) {
                String value = JSONObject.quote(input.getText().toString());
                web.evaluateJavascript("coach.fix(" + value + ")", result -> {
                    if (!attached) return;
                    if ("true".equals(result)) editor(false);
                    else input.setError("Check the moves, FEN or side to move.");
                });
            } else editor(true);
        });
        TextView stop = control(row, "Stop", 58);
        stop.setTextColor(0xffffbd99);
        stop.setOnClickListener(v -> stopSelf());
        web = new WebView(this);
        web.setVerticalScrollBarEnabled(false);
        web.setHorizontalScrollBarEnabled(false);
        panel.addView(web, dp(240), dp(86));
        input = new EditText(this);
        input.setTextColor(0xffffffff);
        input.setHintTextColor(0xffb1c6bf);
        input.setHint("Moves, FEN, undo or sync");
        input.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
        input.setSingleLine(true);
        input.setTextSize(14);
        input.setVisibility(View.GONE);
        panel.addView(input, dp(240), dp(48));
        layout = new WindowManager.LayoutParams(dp(240), WindowManager.LayoutParams.WRAP_CONTENT,
                WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY, PASSIVE
                | WindowManager.LayoutParams.FLAG_HARDWARE_ACCELERATED, PixelFormat.TRANSLUCENT);
        layout.gravity = Gravity.TOP | Gravity.LEFT;
        layout.softInputMode = WindowManager.LayoutParams.SOFT_INPUT_ADJUST_PAN;
        windows.addView(panel, layout);
        attached = true;
        new LocalPage(web, true, () -> {
            if (!attached) return;
            String js = LocalPage.script(web, "screen.js") +
                    "\nwindow.coach=createCoach(JSON.parse(" + JSONObject.quote(config) + "));true";
            web.evaluateJavascript(js, result -> {
                if (!attached) return;
                if (!"true".equals(result)) { failure(); return; }
                ready = true;
                action.setText("Start");
            });
        });
        scan = true;
        ui.post(tick);
    }

    private void editor(boolean open) {
        editing = open;
        InputMethodManager keyboard = getSystemService(InputMethodManager.class);
        if (open) {
            layout.flags &= ~PASSIVE;
            input.setVisibility(View.VISIBLE);
            input.setText("");
            input.requestFocus();
            input.postDelayed(() -> keyboard.showSoftInput(input, InputMethodManager.SHOW_IMPLICIT), 200);
        } else {
            keyboard.hideSoftInputFromWindow(input.getWindowToken(), 0);
            layout.flags |= PASSIVE;
            input.setVisibility(View.GONE);
            sent = null;
        }
        action.setText(open ? "Apply" : "Fix");
        windows.updateViewLayout(panel, layout);
    }

    @Override public void onDestroy() {
        running = false;
        scan = false;
        generation++;
        ui.removeCallbacksAndMessages(null);
        if (projection != null) projection.unregisterCallback(callback);
        if (display != null) display.release();
        if (reader != null) {
            ImageReader current = reader;
            worker.post(current::close);
        }
        if (thread != null) thread.quitSafely();
        if (projection != null) projection.stop();
        if (attached) {
            attached = false;
            windows.removeViewImmediate(panel);
        }
        if (web != null) web.destroy();
        stopForeground(STOP_FOREGROUND_REMOVE);
        super.onDestroy();
    }
}
