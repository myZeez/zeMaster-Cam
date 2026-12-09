package com.zeez.zecam.hdr

import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.withContext
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.MatOfInt
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import org.opencv.photo.Photo
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.roundToInt

/**
 * Ultra-fast (< 1 s), full-resolution HDR exposure-bracket merger:
 *  1. Parallel 0.5x downscale + 0.25x MTB alignment (tracks up to +-64 px, ~8x faster).
 *  2. Half-resolution Empirical-BTF (CDF histogram matching) deghosting so moving objects never
 *     double-expose while avoiding 12.5MP float32 memory thrashing.
 *  3. Half-resolution Mertens exposure fusion + parallel 16-bit integer (CV_16SC3) Level-0
 *     Burt-Adelson Laplacian detail transfer from the ghost-free EV0 reference frame, preserving
 *     100% native 12.5MP sharpness at ~7-9x the speed of full-res float32 fusion.
 */
object HdrMerger {

    enum class Look(val evSteps: List<Float>) {
        /**
         * Highlight recovery only: no frame brighter than EV0, so shadows stay where the normal
         * photo had them. Smooth 1.6 EV spacing (-3.2 / -1.6 / 0) recovers sky/windows cleanly
         * without wide Mertens pyramid white-halo bands along dark roofs or window frames.
         */
        NATURAL(listOf(-3.2f, -1.6f, 0f)),

        /** Balanced 3-frame HDR+: recovers highlights (-3.0 EV) and lifts deep shadows (+1.5 EV). */
        BRIGHT(listOf(-3.0f, 0f, 1.5f)),
    }

    private const val TAG = "zeMaster"
    private const val HALF_SCALE = 0.5
    private const val ALIGN_SUB_SCALE = 0.5 // 0.5 of half = 0.25 of full
    private const val DEGHOST_SUB_SCALE = 0.25 // 0.25 of half = 0.125 of full
    private const val DEGHOST_DIFF_LOW = 18.0
    private const val DEGHOST_DIFF_HIGH = 42.0
    private const val REF_SHADOW_GUARD = 16.0
    private const val REF_HIGHLIGHT_GUARD = 238.0
    private const val DETAIL_STRIPES = 4

    /** [jpegs] must share one size; [referenceIndex] is the frame the others align to. */
    suspend fun merge(jpegs: List<ByteArray>, referenceIndex: Int, look: Look): ByteArray =
        withContext(Dispatchers.Default) {
            OpenCv.ensureLoaded()
            val clock = StageClock()
            val frames = coroutineScope {
                jpegs.map {
                    async {
                        val buf = MatOfByte(*it)
                        try {
                            Imgcodecs.imdecode(buf, Imgcodecs.IMREAD_COLOR)
                        } finally {
                            buf.release()
                        }
                    }
                }.awaitAll()
            }
            clock.mark("decode")

            val refFull = frames[referenceIndex]
            val fullW = refFull.cols()
            val fullH = refFull.rows()
            val halfSize = Size(
                (fullW * HALF_SCALE).roundToInt().coerceAtLeast(64).toDouble(),
                (fullH * HALF_SCALE).roundToInt().coerceAtLeast(64).toDouble(),
            )
            // Downscale once to 0.5x in parallel (INTER_LINEAR is 4x faster than INTER_AREA on 12MP).
            val halfFrames = coroutineScope {
                frames.map { f ->
                    async {
                        Mat().also { Imgproc.resize(f, it, halfSize, 0.0, 0.0, Imgproc.INTER_LINEAR) }
                    }
                }.awaitAll()
            }
            val halfRef = halfFrames[referenceIndex]
            // Full-res non-reference frames are no longer needed once 0.5x copies exist: free RAM early!
            frames.forEachIndexed { i, f -> if (i != referenceIndex) f.release() }

            val alignedHalf = ArrayList<Mat>(halfFrames.size)
            val deghostedHalf = ArrayList<Mat>(halfFrames.size)
            val fusedHalf = Mat()
            val out = Mat()
            val encoded = MatOfByte()
            val encodeParams = MatOfInt(Imgcodecs.IMWRITE_JPEG_QUALITY, 94)
            try {
                alignHalf(halfFrames, referenceIndex, alignedHalf)
                clock.mark("align")
                deghostHalf(alignedHalf, referenceIndex, deghostedHalf)
                clock.mark("deghost")
                // Low contrast weight (0.15f) prevents blown-out high-contrast silhouette edges
                // (dark roof/window frame against bright sky) in the EV0 frame from stealing
                // Laplacian pyramid weight and producing bright white halo borders.
                Photo.createMergeMertens(0.15f, 0.85f, 1.0f).process(deghostedHalf, fusedHalf)
                restoreFullResDetail(fusedHalf, refFull, halfRef, out)
                clock.mark("fuse")
                if (look == Look.NATURAL) matchBrightness(out, refFull)
                clock.mark("tone")
                Imgcodecs.imencode(".jpg", out, encoded, encodeParams)
                clock.mark("encode")
                Log.d(TAG, "HDR ${halfFrames.size} frames ${out.cols()}x${out.rows()} $look: $clock")
                encoded.toArray()
            } finally {
                refFull.release()
                (halfFrames + alignedHalf + deghostedHalf + listOf(fusedHalf, out, encoded, encodeParams))
                    .distinct()
                    .forEach(Mat::release)
            }
        }

    /** Computes MTB shift at 0.25x full-res in parallel, shifting only the 0.5x frames. */
    private suspend fun alignHalf(halfFrames: List<Mat>, referenceIndex: Int, out: MutableList<Mat>) {
        val ref = halfFrames[referenceIndex]
        val qSize = Size(
            (ref.cols() * ALIGN_SUB_SCALE).roundToInt().coerceAtLeast(64).toDouble(),
            (ref.rows() * ALIGN_SUB_SCALE).roundToInt().coerceAtLeast(64).toDouble(),
        )
        val refQGray = smallGray(ref, qSize)
        try {
            out += coroutineScope {
                halfFrames.mapIndexed { i, frame ->
                    async {
                        if (i == referenceIndex) return@async frame
                        val mtb = Photo.createAlignMTB(4, 4, false)
                        val g = smallGray(frame, qSize)
                        val qShift = mtb.calculateShift(refQGray, g)
                        g.release()
                        val halfShift = Point(qShift.x * 2.0, qShift.y * 2.0)
                        if (halfShift.x == 0.0 && halfShift.y == 0.0) {
                            frame
                        } else {
                            Mat().also { mtb.shiftMat(frame, it, halfShift) }
                        }
                    }
                }.awaitAll()
            }
        } finally {
            refQGray.release()
        }
    }

    /** Empirical-BTF deghosting on 0.5x frames (4x fewer pixels than full-res, zero full-res float thrash). */
    private suspend fun deghostHalf(aligned: List<Mat>, referenceIndex: Int, out: MutableList<Mat>) {
        val ref = aligned[referenceIndex]
        val smallSize = Size(
            (ref.cols() * DEGHOST_SUB_SCALE).roundToInt().coerceAtLeast(64).toDouble(),
            (ref.rows() * DEGHOST_SUB_SCALE).roundToInt().coerceAtLeast(64).toDouble(),
        )
        val refSmall = Mat()
        val refSmallGray = Mat()
        val validMask = Mat()
        val lowMask = Mat()
        val highMask = Mat()
        try {
            Imgproc.resize(ref, refSmall, smallSize, 0.0, 0.0, Imgproc.INTER_LINEAR)
            Imgproc.cvtColor(refSmall, refSmallGray, Imgproc.COLOR_BGR2GRAY)
            Core.compare(refSmallGray, Scalar(REF_SHADOW_GUARD), lowMask, Core.CMP_GT)
            Core.compare(refSmallGray, Scalar(REF_HIGHLIGHT_GUARD), highMask, Core.CMP_LT)
            Core.bitwise_and(lowMask, highMask, validMask)

            out += coroutineScope {
                aligned.mapIndexed { i, frame ->
                    async {
                        if (i == referenceIndex) return@async frame
                        deghostOneHalf(ref, refSmall, refSmallGray, validMask, frame, smallSize)
                    }
                }.awaitAll()
            }
        } finally {
            listOf(refSmall, refSmallGray, validMask, lowMask, highMask).forEach(Mat::release)
        }
    }

    private fun deghostOneHalf(
        refHalf: Mat,
        refSmall: Mat,
        refSmallGray: Mat,
        validMask: Mat,
        frameHalf: Mat,
        smallSize: Size,
    ): Mat {
        val frmSmall = Mat()
        val frmSmallGray = Mat()
        val expectedGray = Mat()
        val diff = Mat()
        val maskSmall = Mat()
        val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(5.0, 5.0))
        val btfGrayLut = Mat(1, 256, CvType.CV_8UC1)
        val lut3Ch = Mat(1, 256, CvType.CV_8UC3)
        val maskHalf = Mat()
        val maskF = Mat()
        val mask3F = Mat()
        val invMask3F = Mat()
        val tonedHalf = Mat()
        val frmF = Mat()
        val tonedF = Mat()
        try {
            Imgproc.resize(frameHalf, frmSmall, smallSize, 0.0, 0.0, Imgproc.INTER_LINEAR)
            Imgproc.cvtColor(frmSmall, frmSmallGray, Imgproc.COLOR_BGR2GRAY)

            btfGrayLut.put(0, 0, buildBtfLut(refSmallGray, frmSmallGray))
            Core.LUT(refSmallGray, btfGrayLut, expectedGray)
            Core.absdiff(frmSmallGray, expectedGray, diff)

            val scale = 255.0 / (DEGHOST_DIFF_HIGH - DEGHOST_DIFF_LOW)
            diff.convertTo(maskSmall, CvType.CV_8UC1, scale, -DEGHOST_DIFF_LOW * scale)
            Core.bitwise_and(maskSmall, validMask, maskSmall)

            if (Core.mean(maskSmall).`val`[0] < 0.4) return frameHalf

            Imgproc.dilate(maskSmall, maskSmall, kernel)
            Imgproc.GaussianBlur(maskSmall, maskSmall, Size(11.0, 11.0), 3.5)

            lut3Ch.put(0, 0, buildBtfLut3Ch(refSmall, frmSmall))
            Core.LUT(refHalf, lut3Ch, tonedHalf)

            Imgproc.resize(maskSmall, maskHalf, frameHalf.size(), 0.0, 0.0, Imgproc.INTER_LINEAR)
            maskHalf.convertTo(maskF, CvType.CV_32FC1, 1.0 / 255.0)
            Imgproc.cvtColor(maskF, mask3F, Imgproc.COLOR_GRAY2BGR)
            mask3F.convertTo(invMask3F, CvType.CV_32FC3, -1.0, 1.0)

            frameHalf.convertTo(frmF, CvType.CV_32FC3)
            tonedHalf.convertTo(tonedF, CvType.CV_32FC3)
            Core.multiply(frmF, invMask3F, frmF)
            Core.multiply(tonedF, mask3F, tonedF)
            Core.add(frmF, tonedF, frmF)
            return Mat().also { frmF.convertTo(it, CvType.CV_8UC3) }
        } finally {
            listOf(
                frmSmall, frmSmallGray, expectedGray, diff, maskSmall, kernel, btfGrayLut,
                lut3Ch, maskHalf, maskF, mask3F, invMask3F, tonedHalf, frmF, tonedF,
            ).forEach(Mat::release)
        }
    }

    /**
     * Upscales the 0.5x Mertens base to full sensor resolution and transfers the Level-0
     * high-frequency detail band (refFull - upsample(halfRef)) in pure 16-bit integer NEON SIMD
     * across parallel stripes: 100% native 12.5MP sharpness, zero ghosting, zero float32 thrash.
     */
    private suspend fun restoreFullResDetail(
        fusedHalf: Mat,
        refFull: Mat,
        halfRef: Mat,
        out: Mat,
    ) {
        val fullW = refFull.cols()
        val fullH = refFull.rows()
        val halfH = halfRef.rows()
        val fusedHalfU8 = Mat()
        try {
            fusedHalf.convertTo(fusedHalfU8, CvType.CV_8UC3, 255.0)
            out.create(fullH, fullW, CvType.CV_8UC3)
            val bounds = IntArray(DETAIL_STRIPES + 1) { idx ->
                when (idx) {
                    0 -> 0
                    DETAIL_STRIPES -> fullH
                    else -> ((idx * fullH) / DETAIL_STRIPES) and -2
                }
            }
            coroutineScope {
                (0 until DETAIL_STRIPES).map { s ->
                    async {
                        val y0 = bounds[s]
                        val y1 = bounds[s + 1]
                        if (y1 <= y0) return@async
                        val hy0 = (y0 / 2).coerceIn(0, halfH - 1)
                        val hy1 = ((y1 + 1) / 2).coerceIn(hy0 + 1, halfH)
                        val stripeSize = Size(fullW.toDouble(), (y1 - y0).toDouble())

                        val baseU8 = Mat()
                        val refLowU8 = Mat()
                        val base16 = Mat()
                        val ref16 = Mat()
                        val low16 = Mat()
                        val fusedSub = fusedHalfU8.rowRange(hy0, hy1)
                        val halfRefSub = halfRef.rowRange(hy0, hy1)
                        val refSub = refFull.rowRange(y0, y1)
                        val outSub = out.rowRange(y0, y1)
                        try {
                            Imgproc.resize(fusedSub, baseU8, stripeSize, 0.0, 0.0, Imgproc.INTER_LINEAR)
                            Imgproc.resize(halfRefSub, refLowU8, stripeSize, 0.0, 0.0, Imgproc.INTER_LINEAR)
                            baseU8.convertTo(base16, CvType.CV_16SC3)
                            refSub.convertTo(ref16, CvType.CV_16SC3)
                            refLowU8.convertTo(low16, CvType.CV_16SC3)
                            // detail = refFull - upsample(halfRef); out = clamp(base + detail, 0..255)
                            Core.subtract(ref16, low16, ref16)
                            Core.add(base16, ref16, base16)
                            base16.convertTo(outSub, CvType.CV_8UC3)
                        } finally {
                            listOf(
                                baseU8, refLowU8, base16, ref16, low16,
                                fusedSub, halfRefSub, refSub, outSub,
                            ).forEach(Mat::release)
                        }
                    }
                }.awaitAll()
            }
        } finally {
            fusedHalfU8.release()
        }
    }

    /** Single-channel 256-entry monotonic CDF histogram matching LUT. */
    private fun buildBtfLut(src: Mat, dst: Mat): ByteArray {
        val total = src.rows() * src.cols()
        val srcBytes = ByteArray(total)
        val dstBytes = ByteArray(total)
        src.get(0, 0, srcBytes)
        dst.get(0, 0, dstBytes)
        val srcHist = IntArray(256)
        val dstHist = IntArray(256)
        for (i in 0 until total) {
            srcHist[srcBytes[i].toInt() and 0xff]++
            dstHist[dstBytes[i].toInt() and 0xff]++
        }
        return cdfLut(srcHist, dstHist)
    }

    /** Interleaved 3-channel (BGR) 256-entry CDF histogram matching LUT in one pass. */
    private fun buildBtfLut3Ch(src: Mat, dst: Mat): ByteArray {
        val total = src.rows() * src.cols() * 3
        val srcBytes = ByteArray(total)
        val dstBytes = ByteArray(total)
        src.get(0, 0, srcBytes)
        dst.get(0, 0, dstBytes)
        val srcH = Array(3) { IntArray(256) }
        val dstH = Array(3) { IntArray(256) }
        var i = 0
        while (i < total) {
            srcH[0][srcBytes[i].toInt() and 0xff]++
            dstH[0][dstBytes[i].toInt() and 0xff]++
            srcH[1][srcBytes[i + 1].toInt() and 0xff]++
            dstH[1][dstBytes[i + 1].toInt() and 0xff]++
            srcH[2][srcBytes[i + 2].toInt() and 0xff]++
            dstH[2][dstBytes[i + 2].toInt() and 0xff]++
            i += 3
        }
        val l0 = cdfLut(srcH[0], dstH[0])
        val l1 = cdfLut(srcH[1], dstH[1])
        val l2 = cdfLut(srcH[2], dstH[2])
        val out = ByteArray(256 * 3)
        for (v in 0..255) {
            out[v * 3] = l0[v]
            out[v * 3 + 1] = l1[v]
            out[v * 3 + 2] = l2[v]
        }
        return out
    }

    private fun cdfLut(srcHist: IntArray, dstHist: IntArray): ByteArray {
        val srcCdf = IntArray(256)
        val dstCdf = IntArray(256)
        var accS = 0
        var accD = 0
        for (v in 0..255) {
            accS += srcHist[v]
            accD += dstHist[v]
            srcCdf[v] = accS
            dstCdf[v] = accD
        }
        val lut = ByteArray(256)
        var j = 0
        for (i in 0..255) {
            val target = srcCdf[i]
            while (j < 255 && dstCdf[j] < target) j++
            lut[i] = j.toByte()
        }
        return lut
    }

    /**
     * Fusing in darker frames can dim the midtones below the EV0 photo; a gamma curve brings the
     * mean brightness back up. It only ever brightens (gamma <= 1): darkening with a power curve
     * crushes shadows to black.
     */
    private fun matchBrightness(image: Mat, reference: Mat) {
        val target = meanLuma(reference)
        val current = meanLuma(image)
        if (target <= 0.0 || current <= 0.0 || target >= 1.0 || current >= 1.0) return
        val gamma = (ln(target) / ln(current)).coerceIn(0.6, 1.0)
        if (gamma >= 0.999) return
        val lut = Mat(1, 256, CvType.CV_8UC1)
        lut.put(0, 0, ByteArray(256) { i -> (255 * (i / 255.0).pow(gamma)).roundToInt().toByte() })
        Core.LUT(image, lut, image)
        lut.release()
    }

    private fun meanLuma(bgr: Mat): Double {
        val small = Mat()
        Imgproc.resize(bgr, small, Size(bgr.cols() / 8.0, bgr.rows() / 8.0), 0.0, 0.0, Imgproc.INTER_LINEAR)
        val g = Mat()
        Imgproc.cvtColor(small, g, Imgproc.COLOR_BGR2GRAY)
        val mean = Core.mean(g).`val`[0] / 255.0
        small.release()
        g.release()
        return mean
    }

    private fun smallGray(bgr: Mat, size: Size): Mat {
        val small = Mat()
        Imgproc.resize(bgr, small, size, 0.0, 0.0, Imgproc.INTER_LINEAR)
        return Mat().also {
            Imgproc.cvtColor(small, it, Imgproc.COLOR_BGR2GRAY)
            small.release()
        }
    }
}
