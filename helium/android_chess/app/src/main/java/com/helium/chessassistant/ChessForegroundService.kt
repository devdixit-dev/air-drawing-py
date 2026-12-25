package com.helium.chessassistant

import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.lifecycle.LifecycleService
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch

class ChessForegroundService : LifecycleService() {

    private lateinit var settingsStore: SettingsStore
    private lateinit var config: AppConfig
    private var apiClient: ChessAnalysisClient? = null
    private var screenCapture: ScreenCaptureManager? = null
    private var cameraCapture: CameraCaptureManager? = null
    private var overlay: FloatingMoveOverlay? = null
    private var loopJob: Job? = null

    override fun onCreate() {
        super.onCreate()
        settingsStore = SettingsStore(this)
        config = settingsStore.load()
        ensureNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        super.onStartCommand(intent, flags, startId)
        when (intent?.action) {
            ACTION_STOP -> {
                stopSelf()
                return START_NOT_STICKY
            }

            ACTION_UNDO -> {
                performUndo()
                return START_STICKY
            }

            ACTION_RESET -> {
                performReset()
                return START_STICKY
            }
        }

        config = settingsStore.load()
        apiClient = ChessAnalysisClient(config.serverUrl, config.authToken)
        stopCaptureAndLoop()

        val fgType = if (config.inputSource == InputSource.SCREEN) {
            ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION
        } else {
            ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA
        }

        val initialText = "Watching (${config.inputSource.displayLabel})..."
        ServiceCompat.startForeground(
            this,
            NOTIFICATION_ID,
            buildNotification(initialText),
            fgType,
        )

        if (config.showOverlayPopup) {
            overlay = FloatingMoveOverlay(
                context = this,
                onUndoClick = { performUndo() },
                onResetClick = { performReset() },
                onCloseClick = { stopSelf() },
            ).also { it.show(config.inputSource) }
        }

        if (config.inputSource == InputSource.SCREEN) {
            val resultCode = intent?.getIntExtra(EXTRA_PROJECTION_RESULT_CODE, Activity.RESULT_CANCELED)
                ?: Activity.RESULT_CANCELED
            val resultData: Intent? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                intent?.getParcelableExtra(EXTRA_PROJECTION_DATA, Intent::class.java)
            } else {
                @Suppress("DEPRECATION")
                intent?.getParcelableExtra(EXTRA_PROJECTION_DATA)
            }
            if (resultCode != Activity.RESULT_OK || resultData == null) {
                publishStatus("Screen capture permission missing", null)
                stopSelf()
                return START_NOT_STICKY
            }
            val manager = ScreenCaptureManager(
                context = this,
                resultCode = resultCode,
                resultData = resultData,
                onStopped = { stopSelf() },
            )
            if (!manager.start()) {
                publishStatus("Failed to start screen capture", null)
                stopSelf()
                return START_NOT_STICKY
            }
            screenCapture = manager
        } else {
            val manager = CameraCaptureManager(context = this, lifecycleOwner = this)
            manager.start { errMsg ->
                publishStatus(errMsg, null)
            }
            cameraCapture = manager
        }

        startAnalysisLoop()
        return START_NOT_STICKY
    }

    private fun startAnalysisLoop() {
        val client = apiClient ?: return
        loopJob = lifecycleScope.launch {
            publishStatus("Watching (${config.inputSource.displayLabel})...", null)
            while (isActive) {
                val frameBytes = when (config.inputSource) {
                    InputSource.SCREEN -> screenCapture?.captureJpeg()
                    InputSource.CAMERA -> cameraCapture?.consumeLatestJpeg()
                }
                if (frameBytes != null && frameBytes.isNotEmpty()) {
                    val response = client.analyzeFrame(
                        jpegBytes = frameBytes,
                        perspective = config.playerColor,
                        playerColor = config.playerColor,
                        autoAnalyze = config.autoAnalyze,
                    )
                    if (response.ok) {
                        val sug = response.suggestion
                        val status = if (response.lastMoveSan != null) {
                            "Last: ${response.lastMoveSan}"
                        } else {
                            "Watching (${config.inputSource.displayLabel})"
                        }
                        overlay?.update(config.inputSource, response.engineName, sug, status)
                        updateNotification(
                            if (sug != null) {
                                "Best: ${sug.san} (${sug.fromSquare}→${sug.toSquare}) ${sug.scoreText}"
                            } else {
                                status
                            }
                        )
                        publishStatus(status, sug)
                    } else {
                        val err = response.error ?: "Server error"
                        overlay?.update(config.inputSource, null, null, err)
                        updateNotification(err)
                        publishStatus(err, null)
                    }
                }
                delay(config.pollIntervalMs.coerceIn(200L, 5000L))
            }
        }
    }

    private fun performUndo() {
        val client = apiClient ?: return
        lifecycleScope.launch {
            val response = client.undo()
            val status = if (response.ok) "Undid last move" else (response.error ?: "Undo failed")
            overlay?.update(config.inputSource, response.engineName, response.suggestion, status)
            publishStatus(status, response.suggestion)
        }
    }

    private fun performReset() {
        val client = apiClient ?: return
        lifecycleScope.launch {
            val response = client.reset(
                perspective = config.playerColor,
                playerColor = config.playerColor,
            )
            val status = if (response.ok) "Board reset" else (response.error ?: "Reset failed")
            overlay?.update(config.inputSource, response.engineName, response.suggestion, status)
            publishStatus(status, response.suggestion)
        }
    }

    private fun publishStatus(status: String, suggestion: MoveSuggestion?) {
        val intent = Intent(ACTION_STATUS_UPDATE).apply {
            setPackage(packageName)
            putExtra(EXTRA_STATUS_TEXT, status)
            if (suggestion != null) {
                putExtra(EXTRA_MOVE_SAN, suggestion.san)
                putExtra(EXTRA_MOVE_SCORE, suggestion.scoreText)
                putExtra(
                    EXTRA_MOVE_DETAIL,
                    "${suggestion.fromSquare} → ${suggestion.toSquare}  ${suggestion.reason}".trim(),
                )
            }
        }
        sendBroadcast(intent)
    }

    private fun buildNotification(contentText: String): Notification {
        val openIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        val stopIntent = PendingIntent.getService(
            this,
            1,
            Intent(this, ChessForegroundService::class.java).apply { action = ACTION_STOP },
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )

        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_menu_compass)
            .setContentTitle(getString(R.string.notification_title))
            .setContentText(contentText)
            .setContentIntent(openIntent)
            .setOngoing(true)
            .addAction(android.R.drawable.ic_menu_close_clear_cancel, "Stop", stopIntent)
            .build()
    }

    private fun updateNotification(text: String) {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        nm.notify(NOTIFICATION_ID, buildNotification(text))
    }

    private fun ensureNotificationChannel() {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        val channel = NotificationChannel(
            CHANNEL_ID,
            getString(R.string.notification_channel_name),
            NotificationManager.IMPORTANCE_LOW,
        ).apply {
            description = getString(R.string.notification_channel_description)
        }
        nm.createNotificationChannel(channel)
    }

    private fun stopCaptureAndLoop() {
        loopJob?.cancel()
        loopJob = null
        screenCapture?.stop()
        screenCapture = null
        cameraCapture?.stop()
        cameraCapture = null
        overlay?.dismiss()
        overlay = null
    }

    override fun onDestroy() {
        stopCaptureAndLoop()
        publishStatus("Stopped", null)
        super.onDestroy()
    }

    override fun onBind(intent: Intent): IBinder? = super.onBind(intent)

    companion object {
        const val CHANNEL_ID = "chess_helper_channel"
        const val NOTIFICATION_ID = 1042

        const val ACTION_START = "com.helium.chessassistant.ACTION_START"
        const val ACTION_STOP = "com.helium.chessassistant.ACTION_STOP"
        const val ACTION_UNDO = "com.helium.chessassistant.ACTION_UNDO"
        const val ACTION_RESET = "com.helium.chessassistant.ACTION_RESET"
        const val ACTION_STATUS_UPDATE = "com.helium.chessassistant.ACTION_STATUS_UPDATE"

        const val EXTRA_PROJECTION_RESULT_CODE = "extra_projection_result_code"
        const val EXTRA_PROJECTION_DATA = "extra_projection_data"
        const val EXTRA_STATUS_TEXT = "extra_status_text"
        const val EXTRA_MOVE_SAN = "extra_move_san"
        const val EXTRA_MOVE_SCORE = "extra_move_score"
        const val EXTRA_MOVE_DETAIL = "extra_move_detail"
    }
}
