package com.helium.chessassistant

import android.content.Context

class SettingsStore(context: Context) {

    private val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    fun load(): AppConfig {
        val rawUrl = prefs.getString(KEY_SERVER_URL, DEFAULT_SERVER_URL)?.trim().orEmpty()
        val poll = prefs.getLong(KEY_POLL_INTERVAL_MS, DEFAULT_POLL_MS).coerceIn(200L, 5000L)
        return AppConfig(
            inputSource = InputSource.fromWireName(prefs.getString(KEY_INPUT_SOURCE, null)),
            playerColor = PlayerColor.fromWireName(prefs.getString(KEY_PLAYER_COLOR, null)),
            serverUrl = rawUrl.ifEmpty { DEFAULT_SERVER_URL },
            authToken = prefs.getString(KEY_AUTH_TOKEN, "")?.trim().orEmpty(),
            pollIntervalMs = poll,
            autoAnalyze = prefs.getBoolean(KEY_AUTO_ANALYZE, true),
            showOverlayPopup = prefs.getBoolean(KEY_SHOW_OVERLAY, true),
        )
    }

    fun save(config: AppConfig) {
        prefs.edit()
            .putString(KEY_INPUT_SOURCE, config.inputSource.wireName)
            .putString(KEY_PLAYER_COLOR, config.playerColor.wireName)
            .putString(KEY_SERVER_URL, config.serverUrl.trim().trimEnd('/'))
            .putString(KEY_AUTH_TOKEN, config.authToken.trim())
            .putLong(KEY_POLL_INTERVAL_MS, config.pollIntervalMs.coerceIn(200L, 5000L))
            .putBoolean(KEY_AUTO_ANALYZE, config.autoAnalyze)
            .putBoolean(KEY_SHOW_OVERLAY, config.showOverlayPopup)
            .apply()
    }

    companion object {
        private const val PREFS_NAME = "chess_assistant_prefs"
        private const val KEY_INPUT_SOURCE = "input_source"
        private const val KEY_PLAYER_COLOR = "player_color"
        private const val KEY_SERVER_URL = "server_url"
        private const val KEY_AUTH_TOKEN = "auth_token"
        private const val KEY_POLL_INTERVAL_MS = "poll_interval_ms"
        private const val KEY_AUTO_ANALYZE = "auto_analyze"
        private const val KEY_SHOW_OVERLAY = "show_overlay_popup"
        private const val DEFAULT_SERVER_URL = "http://10.0.2.2:8765"
        private const val DEFAULT_POLL_MS = 700L
    }
}
