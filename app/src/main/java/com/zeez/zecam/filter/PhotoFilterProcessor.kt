package com.zeez.zecam.filter

import android.os.SystemClock
import android.util.Log
import com.zeez.zecam.hdr.ExifCopier
import com.zeez.zecam.hdr.OpenCv
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.withContext
import org.opencv.core.MatOfByte
import org.opencv.core.MatOfInt
import org.opencv.imgcodecs.Imgcodecs
import java.io.File
import kotlin.math.floor
import kotlin.math.roundToInt

/**
 * Applies a [PhotoFilter] 3D LUT to a full-resolution JPEG using parallel 4-stripe fixed-point
 * trilinear interpolation, then restores the original camera EXIF metadata.
 */
object PhotoFilterProcessor {

    private const val TAG = "zeMaster"
    private const val STRIPES = 4
    private const val JPEG_QUALITY = 95
    private const val N = PhotoFilterLut.SIZE
    private const val STRIDE_G = N * 3
    private const val STRIDE_B = N * N * 3

    // Precomputed 0..255 -> lattice index & 8-bit fractional weight (0..256) for division-free lookup.
    private val IDX0 = IntArray(256)
    private val IDX1 = IntArray(256)
    private val FRAC = IntArray(256)

    init {
        val maxF = (N - 1).toDouble()
        for (v in 0..255) {
            val pos = v * maxF / 255.0
            val i0 = floor(pos).toInt().coerceAtMost(N - 2)
            IDX0[v] = i0
            IDX1[v] = i0 + 1
            FRAC[v] = ((pos - i0) * 256.0 + 0.5).toInt().coerceIn(0, 256)
        }
    }

    /**
     * Grades [jpeg] with [filter] at [intensity] (`0f..1f`) and preserves EXIF from [exifSourceJpeg].
     * Returns [jpeg] untouched when [filter] is [PhotoFilter.NONE] or [intensity] <= 0.
     */
    suspend fun apply(
        jpeg: ByteArray,
        filter: PhotoFilter,
        intensity: Float,
        scratchDir: File,
        exifSourceJpeg: ByteArray = jpeg,
        baseDescription: String? = null,
    ): ByteArray {
        val clampedIntensity = intensity.coerceIn(0f, 1f)
        if (filter == PhotoFilter.NONE || clampedIntensity <= 0.001f) return jpeg

        val startMs = SystemClock.elapsedRealtime()
        val gradedJpeg = withContext(Dispatchers.Default) {
            OpenCv.ensureLoaded()
            val lut = PhotoFilterLut.get(filter).rgbTable
            val alpha = (clampedIntensity * 256f).roundToInt().coerceIn(0, 256)
            val invAlpha = 256 - alpha

            val inBuf = MatOfByte(*jpeg)
            val mat = try {
                Imgcodecs.imdecode(inBuf, Imgcodecs.IMREAD_COLOR or Imgcodecs.IMREAD_IGNORE_ORIENTATION)
            } finally {
                inBuf.release()
            }
            check(!mat.empty()) { "Gagal decode JPEG untuk filter" }

            val outBuf = MatOfByte()
            val params = MatOfInt(Imgcodecs.IMWRITE_JPEG_QUALITY, JPEG_QUALITY)
            try {
                val rows = mat.rows()
                val cols = mat.cols()
                val stripeCount = STRIPES.coerceAtMost(rows.coerceAtLeast(1))
                val stripeH = (rows + stripeCount - 1) / stripeCount

                coroutineScope {
                    (0 until stripeCount).map { s ->
                        val y0 = s * stripeH
                        val y1 = minOf(rows, y0 + stripeH)
                        async {
                            if (y0 >= y1) return@async
                            val sub = mat.submat(y0, y1, 0, cols)
                            val bytes = ByteArray((y1 - y0) * cols * 3)
                            try {
                                sub.get(0, 0, bytes)
                                gradeBgrBuffer(bytes, lut, alpha, invAlpha)
                                sub.put(0, 0, bytes)
                            } finally {
                                sub.release()
                            }
                        }
                    }.awaitAll()
                }

                check(Imgcodecs.imencode(".jpg", mat, outBuf, params)) { "Gagal encode JPEG filter" }
                outBuf.toArray()
            } finally {
                mat.release()
                outBuf.release()
                params.release()
            }
        }

        val pct = (clampedIntensity * 100f).roundToInt()
        val filterDesc = "Filter ${filter.description} ($pct%)"
        val fullDesc = if (baseDescription.isNullOrBlank()) filterDesc else "$baseDescription · $filterDesc"
        val withExif = withContext(Dispatchers.IO) {
            ExifCopier.copy(exifSourceJpeg, gradedJpeg, scratchDir, fullDesc)
        }
        Log.d(TAG, "PhotoFilter ${filter.name} ($pct%) applied in ${SystemClock.elapsedRealtime() - startMs} ms")
        return withExif
    }

    private fun gradeBgrBuffer(
        bgr: ByteArray,
        lut: IntArray,
        alpha: Int,
        invAlpha: Int,
    ) {
        val len = bgr.size
        val idx0 = IDX0
        val idx1 = IDX1
        val frac = FRAC
        val fullStrength = alpha >= 256

        var p = 0
        while (p < len) {
            val b = bgr[p].toInt() and 0xFF
            val g = bgr[p + 1].toInt() and 0xFF
            val r = bgr[p + 2].toInt() and 0xFF

            val r0 = idx0[r] * 3
            val r1 = idx1[r] * 3
            val g0 = idx0[g] * STRIDE_G
            val g1 = idx1[g] * STRIDE_G
            val b0 = idx0[b] * STRIDE_B
            val b1 = idx1[b] * STRIDE_B

            val fr = frac[r]
            val ifr = 256 - fr
            val fg = frac[g]
            val ifg = 256 - fg
            val fb = frac[b]
            val ifb = 256 - fb

            val i000 = b0 + g0 + r0
            val i100 = b0 + g0 + r1
            val i010 = b0 + g1 + r0
            val i110 = b0 + g1 + r1
            val i001 = b1 + g0 + r0
            val i101 = b1 + g0 + r1
            val i011 = b1 + g1 + r0
            val i111 = b1 + g1 + r1

            // Trilinear R channel (offset +0 in LUT)
            val r00 = (lut[i000] * ifr + lut[i100] * fr) shr 8
            val r01 = (lut[i010] * ifr + lut[i110] * fr) shr 8
            val r10 = (lut[i001] * ifr + lut[i101] * fr) shr 8
            val r11 = (lut[i011] * ifr + lut[i111] * fr) shr 8
            val rA = (r00 * ifg + r01 * fg) shr 8
            val rB = (r10 * ifg + r11 * fg) shr 8
            val outR = (rA * ifb + rB * fb + 128) shr 8

            // Trilinear G channel (offset +1 in LUT)
            val g00 = (lut[i000 + 1] * ifr + lut[i100 + 1] * fr) shr 8
            val g01 = (lut[i010 + 1] * ifr + lut[i110 + 1] * fr) shr 8
            val g10 = (lut[i001 + 1] * ifr + lut[i101 + 1] * fr) shr 8
            val g11 = (lut[i011 + 1] * ifr + lut[i111 + 1] * fr) shr 8
            val gA = (g00 * ifg + g01 * fg) shr 8
            val gB = (g10 * ifg + g11 * fg) shr 8
            val outG = (gA * ifb + gB * fb + 128) shr 8

            // Trilinear B channel (offset +2 in LUT)
            val b00 = (lut[i000 + 2] * ifr + lut[i100 + 2] * fr) shr 8
            val b01 = (lut[i010 + 2] * ifr + lut[i110 + 2] * fr) shr 8
            val b10 = (lut[i001 + 2] * ifr + lut[i101 + 2] * fr) shr 8
            val b11 = (lut[i011 + 2] * ifr + lut[i111 + 2] * fr) shr 8
            val bA = (b00 * ifg + b01 * fg) shr 8
            val bB = (b10 * ifg + b11 * fg) shr 8
            val outB = (bA * ifb + bB * fb + 128) shr 8

            if (fullStrength) {
                bgr[p] = outB.coerceIn(0, 255).toByte()
                bgr[p + 1] = outG.coerceIn(0, 255).toByte()
                bgr[p + 2] = outR.coerceIn(0, 255).toByte()
            } else {
                bgr[p] = ((b * invAlpha + outB * alpha + 128) shr 8).coerceIn(0, 255).toByte()
                bgr[p + 1] = ((g * invAlpha + outG * alpha + 128) shr 8).coerceIn(0, 255).toByte()
                bgr[p + 2] = ((r * invAlpha + outR * alpha + 128) shr 8).coerceIn(0, 255).toByte()
            }
            p += 3
        }
    }
}
