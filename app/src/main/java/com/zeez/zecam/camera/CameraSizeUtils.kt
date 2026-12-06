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
        val all = map.getOutputSizes(MediaRecorder::class.java)
        val fast = all.filter { map.getOutputMinFrameDuration(MediaRecorder::class.java, it) <= frameDurationNs }
        val wide = fast.filter {
            abs(it.width.toFloat() / it.height - 16f / 9f) < 0.01f && it.width <= maxWidth
        }
        return wide.ifEmpty { fast }.ifEmpty { all.toList() }.maxBy { it.width.toLong() * it.height }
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
