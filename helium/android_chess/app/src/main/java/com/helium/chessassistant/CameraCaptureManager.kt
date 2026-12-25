package com.helium.chessassistant

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.YuvImage
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import java.io.ByteArrayOutputStream
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.max
import kotlin.math.roundToInt

class CameraCaptureManager(
    private val context: Context,
    private val lifecycleOwner: LifecycleOwner,
) {

    private var cameraProvider: ProcessCameraProvider? = null
    private var analysisExecutor: ExecutorService? = null
    private val latestJpeg = AtomicReference<ByteArray?>(null)

    fun start(onError: (String) -> Unit = {}) {
        if (analysisExecutor != null) return
        val executor = Executors.newSingleThreadExecutor()
        analysisExecutor = executor

        val providerFuture = ProcessCameraProvider.getInstance(context)
        providerFuture.addListener(
            {
                try {
                    val provider = providerFuture.get()
                    cameraProvider = provider

                    val analysis = ImageAnalysis.Builder()
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .build()

                    analysis.setAnalyzer(executor) { imageProxy ->
                        try {
                            val jpeg = imageProxyToJpeg(imageProxy)
                            if (jpeg != null) {
                                latestJpeg.set(jpeg)
                            }
                        } finally {
                            imageProxy.close()
                        }
                    }

                    provider.unbindAll()
                    provider.bindToLifecycle(
                        lifecycleOwner,
                        CameraSelector.DEFAULT_BACK_CAMERA,
                        analysis,
                    )
                } catch (exc: Exception) {
                    onError(exc.message ?: "CameraX failed to start")
                }
            },
            ContextCompat.getMainExecutor(context),
        )
    }

    fun consumeLatestJpeg(): ByteArray? = latestJpeg.getAndSet(null)

    fun stop() {
        latestJpeg.set(null)
        val provider = cameraProvider
        cameraProvider = null
        if (provider != null) {
            ContextCompat.getMainExecutor(context).execute {
                try {
                    provider.unbindAll()
                } catch (_: Exception) {
                }
            }
        }
        val executor = analysisExecutor
        analysisExecutor = null
        executor?.shutdownNow()
    }

    private fun imageProxyToJpeg(imageProxy: ImageProxy): ByteArray? {
        val nv21 = yuv420888ToNv21(imageProxy) ?: return null
        val yuvImage = YuvImage(
            nv21,
            ImageFormat.NV21,
            imageProxy.width,
            imageProxy.height,
            null,
        )
        var rawBitmap: Bitmap? = null
        var rotatedBitmap: Bitmap? = null
        var scaledBitmap: Bitmap? = null
        return try {
            val tempStream = ByteArrayOutputStream()
            yuvImage.compressToJpeg(Rect(0, 0, imageProxy.width, imageProxy.height), 90, tempStream)
            val rawBytes = tempStream.toByteArray()
            rawBitmap = BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size) ?: return null

            val rotation = imageProxy.imageInfo.rotationDegrees
            val upright = if (rotation != 0) {
                val matrix = Matrix().apply { postRotate(rotation.toFloat()) }
                rotatedBitmap = Bitmap.createBitmap(
                    rawBitmap,
                    0,
                    0,
                    rawBitmap.width,
                    rawBitmap.height,
                    matrix,
                    true,
                )
                rotatedBitmap
            } else {
                rawBitmap
            }

            val maxSide = max(upright.width, upright.height)
            val finalBitmap = if (maxSide > MAX_DIMENSION_PX) {
                val scale = MAX_DIMENSION_PX.toDouble() / maxSide.toDouble()
                val newW = max(1, (upright.width * scale).roundToInt())
                val newH = max(1, (upright.height * scale).roundToInt())
                scaledBitmap = Bitmap.createScaledBitmap(upright, newW, newH, true)
                scaledBitmap
            } else {
                upright
            }

            ByteArrayOutputStream().use { out ->
                finalBitmap.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, out)
                out.toByteArray()
            }
        } catch (_: Exception) {
            null
        } finally {
            scaledBitmap?.recycle()
            rotatedBitmap?.recycle()
            rawBitmap?.recycle()
        }
    }

    private fun yuv420888ToNv21(image: ImageProxy): ByteArray? {
        if (image.planes.size < 3) return null
        val width = image.width
        val height = image.height
        val ySize = width * height
        val uvSize = width * height / 2
        val nv21 = ByteArray(ySize + uvSize)

        val yPlane = image.planes[0]
        val yBuffer = yPlane.buffer
        var outputOffset = 0
        for (row in 0 until height) {
            val rowStart = row * yPlane.rowStride
            for (col in 0 until width) {
                nv21[outputOffset++] = yBuffer.get(rowStart + col * yPlane.pixelStride)
            }
        }

        val uPlane = image.planes[1]
        val vPlane = image.planes[2]
        val uBuffer = uPlane.buffer
        val vBuffer = vPlane.buffer
        val uvHeight = height / 2
        val uvWidth = width / 2
        for (row in 0 until uvHeight) {
            val uRowStart = row * uPlane.rowStride
            val vRowStart = row * vPlane.rowStride
            for (col in 0 until uvWidth) {
                nv21[outputOffset++] = vBuffer.get(vRowStart + col * vPlane.pixelStride)
                nv21[outputOffset++] = uBuffer.get(uRowStart + col * uPlane.pixelStride)
            }
        }
        return nv21
    }

    companion object {
        private const val MAX_DIMENSION_PX = 720
        private const val JPEG_QUALITY = 82
    }
}
