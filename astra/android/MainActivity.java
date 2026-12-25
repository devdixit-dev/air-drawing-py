package local.astra.chess;

import android.Manifest;
import android.app.Activity;
import android.content.pm.PackageManager;
import android.os.Bundle;
import android.view.WindowInsets;
import android.webkit.*;
import android.content.Intent;
import android.media.projection.MediaProjectionManager;
import android.net.Uri;
import android.provider.Settings;
import android.widget.Toast;
import android.widget.FrameLayout;
import java.util.Arrays;

public final class MainActivity extends Activity {
    private static final int OVERLAY = 10, PROJECT = 11;
    private String position;
    private WebView view;
    private PermissionRequest pending;

    @Override public void onCreate(Bundle saved) {
        super.onCreate(saved);
        if (saved != null) position = saved.getString("position");
        view = new WebView(this);
        FrameLayout frame = new FrameLayout(this);
        frame.setBackgroundColor(0xff101c1c);
        frame.addView(view);
        frame.setOnApplyWindowInsetsListener((v, insets) -> {
            if (android.os.Build.VERSION.SDK_INT >= 35) {
                android.graphics.Insets safe = insets.getInsets(WindowInsets.Type.systemBars()
                    | WindowInsets.Type.displayCutout() | WindowInsets.Type.ime());
                v.setPadding(safe.left, safe.top, safe.right, safe.bottom);
                return WindowInsets.CONSUMED;
            }
            return insets;
        });
        setContentView(frame);
        view.setWebChromeClient(new WebChromeClient() {
            @Override public void onPermissionRequest(PermissionRequest request) {
                if (!LocalPage.ORIGIN.equals(request.getOrigin().toString().replaceAll("/?$", "/")) || pending != null ||
                        !Arrays.asList(request.getResources()).contains(PermissionRequest.RESOURCE_VIDEO_CAPTURE)) {
                    request.deny();
                } else if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                    request.grant(new String[]{PermissionRequest.RESOURCE_VIDEO_CAPTURE});
                } else {
                    pending = request;
                    requestPermissions(new String[]{Manifest.permission.CAMERA}, 1);
                }
            }
            @Override public void onPermissionRequestCanceled(PermissionRequest request) {
                if (pending == request) pending = null;
            }
        });
        view.addJavascriptInterface(new Object() {
            @JavascriptInterface public void begin(String config) {
                runOnUiThread(() -> {
                    if (position != null || isFinishing() || isDestroyed() || !hasWindowFocus()) return;
                    if (ScreenService.running) {
                        message("Stop the current screen coach first.");
                        return;
                    }
                    position = config;
                    try {
                        if (Settings.canDrawOverlays(MainActivity.this)) requestProjection();
                        else startActivityForResult(new Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                                Uri.parse("package:" + getPackageName())), OVERLAY);
                    } catch (RuntimeException e) {
                        message("Screen sharing or floating windows are unavailable.");
                    }
                });
            }
        }, "AstraAndroid");
        new LocalPage(view, false, () -> view.evaluateJavascript(LocalPage.script(view, "launcher.js"), null));
    }

    private void requestProjection() {
        startActivityForResult(getSystemService(MediaProjectionManager.class)
                .createScreenCaptureIntent(), PROJECT);
    }

    private void message(String text) {
        position = null;
        Toast.makeText(this, text, Toast.LENGTH_LONG).show();
    }

    @Override protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (position == null) return;
        try {
            if (request == OVERLAY) {
                if (Settings.canDrawOverlays(this)) requestProjection();
                else message("Allow Astra to display over other apps to show the coach.");
            } else if (request == PROJECT) {
                if (result != RESULT_OK || data == null) {
                    message("Screen sharing cancelled.");
                    return;
                }
                startForegroundService(new Intent(this, ScreenService.class)
                        .putExtra("grant", data).putExtra("position", position));
                position = null;
            }
        } catch (RuntimeException e) {
            message("Unable to start sharing. Try Screen coach again.");
        }
    }

    @Override protected void onSaveInstanceState(Bundle out) {
        super.onSaveInstanceState(out);
        out.putString("position", position);
    }

    @Override public void onRequestPermissionsResult(int code, String[] permissions, int[] results) {
        super.onRequestPermissionsResult(code, permissions, results);
        if (code == 1 && pending != null) {
            if (results.length > 0 && results[0] == PackageManager.PERMISSION_GRANTED)
                pending.grant(new String[]{PermissionRequest.RESOURCE_VIDEO_CAPTURE});
            else pending.deny();
            pending = null;
        }
    }

    @Override protected void onPause() {
        view.evaluateJavascript("window.stopAstraCamera?.()", null);
        view.onPause();
        super.onPause();
    }
    @Override protected void onResume() {
        super.onResume();
        view.onResume();
    }
    @Override protected void onDestroy() {
        view.destroy();
        super.onDestroy();
    }
}
