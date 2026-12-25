package com.helium.chessassistant

import android.util.Base64
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.io.IOException
import java.util.concurrent.TimeUnit

class ChessAnalysisClient(
    private val baseUrl: String,
    private val authToken: String = "",
) {

    private val client: OkHttpClient = OkHttpClient.Builder()
        .connectTimeout(4, TimeUnit.SECONDS)
        .readTimeout(6, TimeUnit.SECONDS)
        .writeTimeout(6, TimeUnit.SECONDS)
        .build()

    private val normalizedBase: String = baseUrl.trim().trimEnd('/')

    private fun Request.Builder.withOptionalAuth(): Request.Builder {
        val token = authToken.trim()
        if (token.isNotEmpty()) {
            header("Authorization", "Bearer $token")
        }
        return this
    }

    suspend fun health(): HealthResponse = withContext(Dispatchers.IO) {
        val request = Request.Builder()
            .url("$normalizedBase/health")
            .get()
            .withOptionalAuth()
            .build()

        executeJson(request) { json ->
            HealthResponse(
                ok = json.optBoolean("ok", false),
                engineName = json.optNullableString("engine_name"),
                fen = json.optNullableString("fen"),
                turn = json.optNullableString("turn"),
                playerColor = json.optNullableString("player_color"),
                lastMoveSan = json.optNullableString("last_move_san"),
                suggestion = parseSuggestion(json.optJSONObject("suggestion")),
                error = json.optNullableString("error"),
            )
        } ?: HealthResponse(
            ok = false,
            engineName = null,
            fen = null,
            turn = null,
            playerColor = null,
            lastMoveSan = null,
            suggestion = null,
            error = "Unable to reach $normalizedBase/health",
        )
    }

    suspend fun analyzeFrame(
        jpegBytes: ByteArray,
        perspective: PlayerColor,
        playerColor: PlayerColor,
        autoAnalyze: Boolean,
    ): FrameAnalysisResponse = withContext(Dispatchers.IO) {
        val payload = JSONObject().apply {
            put("image_base64", Base64.encodeToString(jpegBytes, Base64.NO_WRAP))
            put("perspective", perspective.wireName)
            put("player_color", playerColor.wireName)
            put("auto_analyze", autoAnalyze)
        }
        val request = Request.Builder()
            .url("$normalizedBase/frame")
            .post(payload.toString().toRequestBody(JSON_MEDIA_TYPE))
            .withOptionalAuth()
            .build()

        parseFrameRequest(request)
    }

    suspend fun analyzeFen(fen: String): FrameAnalysisResponse = withContext(Dispatchers.IO) {
        val payload = JSONObject().put("fen", fen.trim())
        val request = Request.Builder()
            .url("$normalizedBase/analyze_fen")
            .post(payload.toString().toRequestBody(JSON_MEDIA_TYPE))
            .withOptionalAuth()
            .build()

        parseFrameRequest(request)
    }

    suspend fun reset(
        fen: String? = null,
        perspective: PlayerColor? = null,
        playerColor: PlayerColor? = null,
    ): FrameAnalysisResponse = withContext(Dispatchers.IO) {
        val payload = JSONObject().apply {
            if (!fen.isNullOrBlank()) put("fen", fen.trim())
            if (perspective != null) put("perspective", perspective.wireName)
            if (playerColor != null) put("player_color", playerColor.wireName)
        }
        val request = Request.Builder()
            .url("$normalizedBase/reset")
            .post(payload.toString().toRequestBody(JSON_MEDIA_TYPE))
            .withOptionalAuth()
            .build()

        parseFrameRequest(request)
    }

    suspend fun undo(): FrameAnalysisResponse = withContext(Dispatchers.IO) {
        val request = Request.Builder()
            .url("$normalizedBase/undo")
            .post("{}".toRequestBody(JSON_MEDIA_TYPE))
            .withOptionalAuth()
            .build()

        parseFrameRequest(request)
    }

    private fun parseFrameRequest(request: Request): FrameAnalysisResponse {
        return try {
            client.newCall(request).execute().use { response ->
                val rawBody = response.body?.string().orEmpty()
                val json = try {
                    if (rawBody.isNotBlank()) JSONObject(rawBody) else JSONObject()
                } catch (_: Exception) {
                    JSONObject()
                }
                if (!response.isSuccessful) {
                    val errMsg = json.optNullableString("error")
                        ?: "HTTP ${response.code}: ${response.message}"
                    return FrameAnalysisResponse(
                        ok = false,
                        moveDetected = false,
                        lastMoveSan = null,
                        fen = null,
                        turn = null,
                        engineName = null,
                        suggestion = null,
                        error = errMsg,
                    )
                }
                FrameAnalysisResponse(
                    ok = json.optBoolean("ok", true),
                    moveDetected = json.optBoolean("move_detected", false),
                    lastMoveSan = json.optNullableString("last_move_san"),
                    fen = json.optNullableString("fen"),
                    turn = json.optNullableString("turn"),
                    engineName = json.optNullableString("engine_name"),
                    suggestion = parseSuggestion(json.optJSONObject("suggestion")),
                    error = json.optNullableString("error"),
                )
            }
        } catch (exc: IOException) {
            FrameAnalysisResponse(
                ok = false,
                moveDetected = false,
                lastMoveSan = null,
                fen = null,
                turn = null,
                engineName = null,
                suggestion = null,
                error = exc.message ?: "Network error",
            )
        }
    }

    private fun <T> executeJson(request: Request, mapper: (JSONObject) -> T): T? {
        return try {
            client.newCall(request).execute().use { response ->
                val rawBody = response.body?.string().orEmpty()
                if (!response.isSuccessful || rawBody.isBlank()) {
                    return null
                }
                mapper(JSONObject(rawBody))
            }
        } catch (_: Exception) {
            null
        }
    }

    private fun parseSuggestion(obj: JSONObject?): MoveSuggestion? {
        if (obj == null) return null
        val san = obj.optNullableString("san") ?: return null
        val pvArray: JSONArray? = obj.optJSONArray("pv_san")
        val pvList = buildList {
            if (pvArray != null) {
                for (i in 0 until pvArray.length()) {
                    add(pvArray.optString(i))
                }
            }
        }
        val scoreCp = if (obj.has("score_cp") && !obj.isNull("score_cp")) {
            obj.optInt("score_cp")
        } else {
            null
        }
        return MoveSuggestion(
            fen = obj.optString("fen", ""),
            uci = obj.optString("uci", ""),
            san = san,
            fromSquare = obj.optString("from_square", ""),
            toSquare = obj.optString("to_square", ""),
            scoreText = obj.optString("score_text", "0.0"),
            scoreCp = scoreCp,
            pvSan = pvList,
            engineName = obj.optString("engine_name", "AlphaBeta"),
            reason = obj.optString("reason", ""),
        )
    }

    private fun JSONObject.optNullableString(key: String): String? {
        if (!has(key) || isNull(key)) return null
        return optString(key).takeIf { it.isNotEmpty() }
    }

    companion object {
        private val JSON_MEDIA_TYPE = "application/json; charset=utf-8".toMediaType()
    }
}
