package com.helium.chessassistant

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.PixelFormat
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.view.Gravity
import android.view.LayoutInflater
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import com.helium.chessassistant.databinding.OverlayMovePopupBinding

class FloatingMoveOverlay(
    private val context: Context,
    private val onUndoClick: () -> Unit,
    private val onResetClick: () -> Unit,
    private val onCloseClick: () -> Unit,
) {

    private val windowManager = context.getSystemService(Context.WINDOW_SERVICE) as WindowManager
    private val mainHandler = Handler(Looper.getMainLooper())
    private var binding: OverlayMovePopupBinding? = null
    private var layoutParams: WindowManager.LayoutParams? = null

    fun canShow(): Boolean = Settings.canDrawOverlays(context)

    @SuppressLint("ClickableViewAccessibility")
    fun show(source: InputSource) {
        mainHandler.post {
            if (binding != null || !canShow()) return@post

            val popupBinding = OverlayMovePopupBinding.inflate(LayoutInflater.from(context))
            popupBinding.tvOverlaySource.text = source.displayLabel
            popupBinding.btnOverlayUndo.setOnClickListener { onUndoClick() }
            popupBinding.btnOverlayReset.setOnClickListener { onResetClick() }
            popupBinding.btnOverlayClose.setOnClickListener { onCloseClick() }

            val params = WindowManager.LayoutParams(
                WindowManager.LayoutParams.WRAP_CONTENT,
                WindowManager.LayoutParams.WRAP_CONTENT,
                WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
                WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                    WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
                PixelFormat.TRANSLUCENT,
            ).apply {
                gravity = Gravity.TOP or Gravity.START
                x = 24
                y = 140
            }

            attachDragListener(popupBinding.overlayHeader, popupBinding.root, params)

            try {
                windowManager.addView(popupBinding.root, params)
                binding = popupBinding
                layoutParams = params
            } catch (_: Exception) {
                binding = null
                layoutParams = null
            }
        }
    }

    fun update(
        source: InputSource,
        engineName: String?,
        suggestion: MoveSuggestion?,
        statusText: String?,
    ) {
        mainHandler.post {
            val popup = binding ?: return@post
            popup.tvOverlaySource.text = source.displayLabel
            popup.tvOverlayEngine.text = engineName ?: "AlphaBeta"
            if (suggestion != null) {
                popup.tvOverlayMove.text = suggestion.san
                popup.tvOverlayScore.text = suggestion.scoreText
                popup.tvOverlayCoords.text = "${suggestion.fromSquare} → ${suggestion.toSquare}"
                popup.tvOverlayReason.text = suggestion.reason
            } else {
                popup.tvOverlayMove.text = "--"
                popup.tvOverlayScore.text = "0.0"
                popup.tvOverlayCoords.text = statusText ?: "Watching..."
                popup.tvOverlayReason.text = ""
            }
        }
    }

    fun dismiss() {
        mainHandler.post {
            val popup = binding ?: return@post
            binding = null
            layoutParams = null
            try {
                windowManager.removeView(popup.root)
            } catch (_: Exception) {
            }
        }
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun attachDragListener(
        handle: View,
        root: View,
        params: WindowManager.LayoutParams,
    ) {
        var initialX = 0
        var initialY = 0
        var touchX = 0f
        var touchY = 0f

        handle.setOnTouchListener { _, event ->
            when (event.action) {
                MotionEvent.ACTION_DOWN -> {
                    initialX = params.x
                    initialY = params.y
                    touchX = event.rawX
                    touchY = event.rawY
                    true
                }

                MotionEvent.ACTION_MOVE -> {
                    params.x = initialX + (event.rawX - touchX).toInt()
                    params.y = initialY + (event.rawY - touchY).toInt()
                    try {
                        windowManager.updateViewLayout(root, params)
                    } catch (_: Exception) {
                    }
                    true
                }

                else -> false
            }
        }
    }
}
