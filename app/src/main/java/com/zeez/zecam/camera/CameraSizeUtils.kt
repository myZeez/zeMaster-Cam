package com.zeez.zecam.camera

import android.graphics.SurfaceTexture
import android.hardware.camera2.params.StreamConfigurationMap
import android.media.MediaRecorder
import android.util.Size
import kotlin.math.abs
import kotlin.math.max

object CameraSizeUtils {

    // Preview streams above ~1080p aren't guaranteed alongside a max-size JPEG stream.
    private const val MAX_PREVIEW_LONG_SIDE = 1920

    fun largestSize(sizes: Array<Size>): Size =
        sizes.maxBy { it.width.toLong() * it.height }

    /** Largest 16:9 encoder size up to [maxWidth] that the sensor can deliver at the target frame rate. */
    fun chooseVideoSize(map: StreamConfigurationMap, frameDurationNs: Long, maxWidth: Int): Size {
        val all = map.getOutputSizes(MediaRecorder::class.java).orEmpty()
        val maxDurNs = (frameDurationNs * 106L) / 100L // allow 16.67ms..17.6ms rounding for 60fps
        val withinCap = all.filter { it.width <= maxWidth }.ifEmpty { all.toList() }
        val fast = withinCap.filter { map.getOutputMinFrameDuration(MediaRecorder::class.java, it) <= maxDurNs }
        val wideFast = fast.filter { abs(it.width.toFloat() / it.height - 16f / 9f) < 0.02f }
        if (wideFast.isNotEmpty()) return wideFast.maxBy { it.width.toLong() * it.height }
        if (fast.isNotEmpty()) return fast.maxBy { it.width.toLong() * it.height }
        val wideCap = withinCap.filter { abs(it.width.toFloat() / it.height - 16f / 9f) < 0.02f }
        return wideCap.ifEmpty { withinCap }.maxBy { it.width.toLong() * it.height }
    }

    fun choosePreviewSize(map: StreamConfigurationMap, captureSize: Size): Size {
        val all = map.getOutputSizes(SurfaceTexture::class.java)
        val targetRatio = captureSize.width.toFloat() / captureSize.height
        val fitsLimit = all.filter { max(it.width, it.height) <= MAX_PREVIEW_LONG_SIDE }
        val sameRatio = fitsLimit.filter {
            abs(it.width.toFloat() / it.height - targetRatio) < 0.01f
        }
        return sameRatio.ifEmpty { fitsLimit }.ifEmpty { all.toList() }
            .maxBy { it.width.toLong() * it.height }
    }
}
