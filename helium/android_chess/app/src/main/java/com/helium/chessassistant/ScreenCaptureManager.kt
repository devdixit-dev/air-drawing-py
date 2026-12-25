package com.helium.chessassistant

import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.PixelFormat
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.Image
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Handler
import android.os.HandlerThread
import android.util.DisplayMetrics
import android.view.WindowManager
import java.io.ByteArrayOutputStream
import kotlin.math.max
import kotlin.math.roundToInt

class ScreenCaptureManager(
    private val context: Context,
    private val resultCode: Int,
    private val resultData: Intent,
    private val onStopped: () -> Unit = {},
) {

    private var projection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var handlerThread: HandlerThread? = null
    private var handler: Handler? = null

    private var captureWidth: Int = 0
    private var captureHeight: Int = 0

    private val projectionCallback = object : MediaProjection.Callback() {
        override fun onStop() {
            stop()
            onStopped()
        }
    }

    fun start(): Boolean {
        if (projection != null) return true

        val metrics = resolveDisplayMetrics()
        val rawW = max(1, metrics.widthPixels)
        val rawH = max(1, metrics.heightPixels)
        val scale = minOf(1.0, MAX_DIMENSION_PX.toDouble() / max(rawW, rawH).toDouble())
        captureWidth = max(1, (rawW * scale).roundToInt())
        captureHeight = max(1, (rawH * scale).roundToInt())

        val manager = context.getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        val mediaProjection = manager.getMediaProjection(resultCode, resultData) ?: return false

        val thread = HandlerThread("ChessScreenCapture").apply { start() }
        val bgHandler = Handler(thread.looper)
        handlerThread = thread
        handler = bgHandler

        // Android 14+ requires registering a callback BEFORE createVirtualDisplay().
        mediaProjection.registerCallback(projectionCallback, bgHandler)

        val reader = ImageReader.newInstance(
            captureWidth,
            captureHeight,
            PixelFormat.RGBA_8888,
            2,
        )
        val display = mediaProjection.createVirtualDisplay(
            "ChessHelperScreenCapture",
            captureWidth,
            captureHeight,
            metrics.densityDpi,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            reader.surface,
            null,
            bgHandler,
        )

        projection = mediaProjection
        imageReader = reader
        virtualDisplay = display
        return true
    }

    fun captureJpeg(): ByteArray? {
        val reader = imageReader ?: return null
        val image: Image = reader.acquireLatestImage() ?: return null
        var rawBitmap: Bitmap? = null
        var croppedBitmap: Bitmap? = null
        return try {
            val plane = image.planes[0]
            val buffer = plane.buffer
            val pixelStride = plane.pixelStride
            val rowStride = plane.rowStride
            val rowPadding = rowStride - pixelStride * image.width
            val paddedWidth = image.width + if (pixelStride > 0) rowPadding / pixelStride else 0

            rawBitmap = Bitmap.createBitmap(paddedWidth, image.height, Bitmap.Config.ARGB_8888)
            rawBitmap.copyPixelsFromBuffer(buffer)

            val outputBitmap = if (paddedWidth != image.width) {
                croppedBitmap = Bitmap.createBitmap(rawBitmap, 0, 0, image.width, image.height)
                croppedBitmap
            } else {
                rawBitmap
            }

            ByteArrayOutputStream().use { out ->
                outputBitmap.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, out)
                out.toByteArray()
            }
        } catch (_: Exception) {
            null
        } finally {
            image.close()
            croppedBitmap?.recycle()
            rawBitmap?.recycle()
        }
    }

    fun stop() {
        val activeDisplay = virtualDisplay
        virtualDisplay = null
        activeDisplay?.release()

        val activeReader = imageReader
        imageReader = null
        activeReader?.close()

        val activeProjection = projection
        projection = null
        if (activeProjection != null) {
            try {
                activeProjection.unregisterCallback(projectionCallback)
            } catch (_: Exception) {
            }
            activeProjection.stop()
        }

        val activeThread = handlerThread
        handlerThread = null
        handler = null
        activeThread?.quitSafely()
    }

    @Suppress("DEPRECATION")
    private fun resolveDisplayMetrics(): DisplayMetrics {
        val wm = context.getSystemService(Context.WINDOW_SERVICE) as WindowManager
        val metrics = DisplayMetrics()
        wm.defaultDisplay.getRealMetrics(metrics)
        return metrics
    }

    companion object {
        private const val MAX_DIMENSION_PX = 720
        private const val JPEG_QUALITY = 82
    }
}
