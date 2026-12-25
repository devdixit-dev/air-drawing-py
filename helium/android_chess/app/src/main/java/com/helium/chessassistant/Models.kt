package com.helium.chessassistant

enum class InputSource(val wireName: String, val displayLabel: String) {
    SCREEN("screen", "SCREEN"),
    CAMERA("camera", "CAMERA");

    companion object {
        fun fromWireName(value: String?): InputSource =
            entries.firstOrNull { it.wireName.equals(value, ignoreCase = true) } ?: SCREEN
    }
}

enum class PlayerColor(val wireName: String) {
    WHITE("white"),
    BLACK("black");

    companion object {
        fun fromWireName(value: String?): PlayerColor =
            entries.firstOrNull { it.wireName.equals(value, ignoreCase = true) } ?: WHITE
    }
}

data class MoveSuggestion(
    val fen: String,
    val uci: String,
    val san: String,
    val fromSquare: String,
    val toSquare: String,
    val scoreText: String,
    val scoreCp: Int?,
    val pvSan: List<String>,
    val engineName: String,
    val reason: String,
)

data class FrameAnalysisResponse(
    val ok: Boolean,
    val moveDetected: Boolean,
    val lastMoveSan: String?,
    val fen: String?,
    val turn: String?,
    val engineName: String?,
    val suggestion: MoveSuggestion?,
    val error: String?,
)

data class HealthResponse(
    val ok: Boolean,
    val engineName: String?,
    val fen: String?,
    val turn: String?,
    val playerColor: String?,
    val lastMoveSan: String?,
    val suggestion: MoveSuggestion?,
    val error: String?,
)

data class AppConfig(
    val inputSource: InputSource = InputSource.SCREEN,
    val playerColor: PlayerColor = PlayerColor.WHITE,
    val serverUrl: String = "http://10.0.2.2:8765",
    val authToken: String = "",
    val pollIntervalMs: Long = 700L,
    val autoAnalyze: Boolean = true,
    val showOverlayPopup: Boolean = true,
)
