package com.helium.chessassistant

import android.Manifest
import android.app.Activity
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import com.helium.chessassistant.databinding.ActivityMainBinding
import kotlinx.coroutines.launch

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var settingsStore: SettingsStore

    private val statusReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            if (intent?.action != ChessForegroundService.ACTION_STATUS_UPDATE) return
            val status = intent.getStringExtra(ChessForegroundService.EXTRA_STATUS_TEXT).orEmpty()
            if (status.isNotEmpty()) {
                binding.tvStatus.text = status
            }
            val san = intent.getStringExtra(ChessForegroundService.EXTRA_MOVE_SAN)
            if (!san.isNullOrEmpty()) {
                binding.tvLatestMove.text = san
                binding.tvLatestScore.text =
                    intent.getStringExtra(ChessForegroundService.EXTRA_MOVE_SCORE) ?: "0.0"
                binding.tvLatestDetail.text =
                    intent.getStringExtra(ChessForegroundService.EXTRA_MOVE_DETAIL).orEmpty()
            }
        }
    }

    private val notificationPermLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted ->
        if (!granted) {
            binding.tvStatus.text = "Notification permission denied; continuing."
        }
        continueStartFlow()
    }

    private val cameraPermLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted ->
        if (granted) {
            startCameraService()
        } else {
            binding.tvStatus.text = "Camera permission is required for Camera Capture mode."
        }
    }

    private val screenCaptureLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult(),
    ) { result ->
        val data = result.data
        if (result.resultCode == Activity.RESULT_OK && data != null) {
            startScreenService(result.resultCode, data)
        } else {
            binding.tvStatus.text = "Screen capture permission cancelled."
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        settingsStore = SettingsStore(this)
        populateUi(settingsStore.load())

        binding.btnSaveSettings.setOnClickListener {
            val config = readConfigFromUi()
            settingsStore.save(config)
            binding.tvStatus.text = "Settings saved (${config.inputSource.displayLabel})."
        }

        binding.btnTestServer.setOnClickListener {
            val config = readConfigFromUi()
            settingsStore.save(config)
            binding.tvStatus.text = "Checking ${config.serverUrl}/health..."
            lifecycleScope.launch {
                val client = ChessAnalysisClient(config.serverUrl, config.authToken)
                val res = client.health()
                if (res.ok) {
                    binding.tvStatus.text =
                        "Connected: ${res.engineName ?: "Server OK"} (turn: ${res.turn ?: "?"})"
                } else {
                    binding.tvStatus.text = res.error ?: "Failed to connect to server."
                }
            }
        }

        binding.btnOverlayPermission.setOnClickListener {
            if (Settings.canDrawOverlays(this)) {
                binding.tvStatus.text = "Floating overlay permission already granted."
            } else {
                val intent = Intent(
                    Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                    Uri.parse("package:$packageName"),
                )
                startActivity(intent)
            }
        }

        binding.btnStartService.setOnClickListener {
            val config = readConfigFromUi()
            settingsStore.save(config)
            if (config.showOverlayPopup && !Settings.canDrawOverlays(this)) {
                binding.tvStatus.text =
                    "Grant Floating Overlay Permission above to see the popup over chess apps."
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
                ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) !=
                PackageManager.PERMISSION_GRANTED
            ) {
                notificationPermLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
            } else {
                continueStartFlow()
            }
        }

        binding.btnStopService.setOnClickListener {
            val stopIntent = Intent(this, ChessForegroundService::class.java).apply {
                action = ChessForegroundService.ACTION_STOP
            }
            startService(stopIntent)
            binding.tvStatus.text = "Stop requested."
        }
    }

    override fun onStart() {
        super.onStart()
        val filter = IntentFilter(ChessForegroundService.ACTION_STATUS_UPDATE)
        ContextCompat.registerReceiver(
            this,
            statusReceiver,
            filter,
            ContextCompat.RECEIVER_NOT_EXPORTED,
        )
    }

    override fun onStop() {
        try {
            unregisterReceiver(statusReceiver)
        } catch (_: IllegalArgumentException) {
        }
        super.onStop()
    }

    private fun continueStartFlow() {
        val config = readConfigFromUi()
        if (config.inputSource == InputSource.SCREEN) {
            val manager = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
            screenCaptureLauncher.launch(manager.createScreenCaptureIntent())
        } else {
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED
            ) {
                startCameraService()
            } else {
                cameraPermLauncher.launch(Manifest.permission.CAMERA)
            }
        }
    }

    private fun startScreenService(resultCode: Int, data: Intent) {
        val intent = Intent(this, ChessForegroundService::class.java).apply {
            action = ChessForegroundService.ACTION_START
            putExtra(ChessForegroundService.EXTRA_PROJECTION_RESULT_CODE, resultCode)
            putExtra(ChessForegroundService.EXTRA_PROJECTION_DATA, data)
        }
        ContextCompat.startForegroundService(this, intent)
        binding.tvStatus.text = "Starting Screen Capture in background..."
    }

    private fun startCameraService() {
        val intent = Intent(this, ChessForegroundService::class.java).apply {
            action = ChessForegroundService.ACTION_START
        }
        ContextCompat.startForegroundService(this, intent)
        binding.tvStatus.text = "Starting Camera Capture in background..."
    }

    private fun populateUi(config: AppConfig) {
        if (config.inputSource == InputSource.SCREEN) {
            binding.rbSourceScreen.isChecked = true
        } else {
            binding.rbSourceCamera.isChecked = true
        }
        if (config.playerColor == PlayerColor.WHITE) {
            binding.rbColorWhite.isChecked = true
        } else {
            binding.rbColorBlack.isChecked = true
        }
        binding.etServerUrl.setText(config.serverUrl)
        binding.etAuthToken.setText(config.authToken)
        binding.etPollInterval.setText(config.pollIntervalMs.toString())
        binding.swAutoAnalyze.isChecked = config.autoAnalyze
        binding.swShowOverlay.isChecked = config.showOverlayPopup
    }

    private fun readConfigFromUi(): AppConfig {
        val source = if (binding.rbSourceCamera.isChecked) InputSource.CAMERA else InputSource.SCREEN
        val color = if (binding.rbColorBlack.isChecked) PlayerColor.BLACK else PlayerColor.WHITE
        val url = binding.etServerUrl.text?.toString()?.trim().orEmpty()
            .ifEmpty { getString(R.string.default_server_url) }
        val token = binding.etAuthToken.text?.toString()?.trim().orEmpty()
        val poll = binding.etPollInterval.text?.toString()?.trim()?.toLongOrNull()
            ?.coerceIn(200L, 5000L) ?: 700L
        return AppConfig(
            inputSource = source,
            playerColor = color,
            serverUrl = url.trimEnd('/'),
            authToken = token,
            pollIntervalMs = poll,
            autoAnalyze = binding.swAutoAnalyze.isChecked,
            showOverlayPopup = binding.swShowOverlay.isChecked,
        )
    }
}
