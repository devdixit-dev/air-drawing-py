package local.astra.chess;

import android.webkit.*;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;

// Only bundled code can access the activity bridge. The service uses a
// separate origin with storage disabled to leave the user's study untouched.
final class LocalPage extends WebViewClient {
    static final String ORIGIN = "https://astra.invalid/";
    private final String origin;
    private final Runnable loaded;

    LocalPage(WebView web, boolean coach, Runnable loaded) {
        origin = coach ? "https://coach.astra.invalid/" : ORIGIN;
        this.loaded = loaded;
        WebSettings settings = web.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(!coach);
        settings.setAllowContentAccess(false);
        settings.setAllowFileAccess(false);
        settings.setMediaPlaybackRequiresUserGesture(false);
        web.setBackgroundColor(0xff101c1c);
        web.setWebViewClient(this);
        web.loadUrl(origin);
    }

    @Override public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
        return true;
    }

    @Override public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest request) {
        if (request.isForMainFrame() && origin.equals(request.getUrl().toString())) {
            try {
                return new WebResourceResponse("text/html", "UTF-8",
                        view.getContext().getAssets().open("AstraChess.html"));
            } catch (IOException ignored) { }
        }
        return new WebResourceResponse("text/plain", "UTF-8", null);
    }

    @Override public void onPageFinished(WebView view, String url) {
        if (origin.equals(url)) loaded.run();
    }

    static String script(WebView web, String name) {
        try (InputStream in = web.getContext().getAssets().open(name);
             ByteArrayOutputStream out = new ByteArrayOutputStream()) {
            byte[] buf = new byte[4096];
            int n;
            while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
            return new String(out.toByteArray(), StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new IllegalStateException(e);
        }
    }
}
