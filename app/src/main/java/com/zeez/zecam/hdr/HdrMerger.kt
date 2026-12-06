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
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import org.opencv.photo.Photo
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.roundToInt

/**
 * Merges an exposure bracket into one image: each frame is shifted onto the reference with
 * median-threshold-bitmap alignment (insensitive to brightness differences), deghosted against
 * the EV0 reference using Empirical Brightness Transfer Functions (CDF histogram matching) so
 * moving people/vehicles/foliage never double-expose, then blended with Mertens exposure fusion.
 */
object HdrMerger {

    enum class Look(val evSteps: List<Float>) {
        /**
         * Highlight recovery only: no frame brighter than EV0, so shadows stay where the normal
         * photo had them. -6 EV holds windows and sky.
         */
        NATURAL(listOf(-6f, -3f, 0f)),

        /** Adds a +2 EV frame, so shadows are lifted too: flatter and brighter. */
        BRIGHT(listOf(-6f, -3f, 0f, 2f)),
    }

    private const val TAG = "zeMaster"
    private const val DEGHOST_SCALE = 0.25
    private const val DEGHOST_DIFF_LOW = 18.0
    private const val DEGHOST_DIFF_HIGH = 42.0
    private const val REF_SHADOW_GUARD = 16.0
    private const val REF_HIGHLIGHT_GUARD = 238.0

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

            val aligned = ArrayList<Mat>(frames.size)
            val deghosted = ArrayList<Mat>(frames.size)
            val fused = Mat()
            val out = Mat()
            val encoded = MatOfByte()
            val encodeParams = MatOfInt(Imgcodecs.IMWRITE_JPEG_QUALITY, 95)
            try {
                align(frames, referenceIndex, aligned)
                clock.mark("align")
                deghost(aligned, referenceIndex, deghosted)
                clock.mark("deghost")
                // OpenCV defaults exposure weight to 0, which lets the darkest frame win in the
                // shadows; Mertens' paper weights contrast, saturation and exposedness equally.
                Photo.createMergeMertens(1f, 1f, 1f).process(deghosted, fused)
                fused.convertTo(out, CvType.CV_8UC3, 255.0)
                clock.mark("fuse")
                if (look == Look.NATURAL) matchBrightness(out, frames[referenceIndex])
                clock.mark("tone")
                Imgcodecs.imencode(".jpg", out, encoded, encodeParams)
                clock.mark("encode")
                Log.d(TAG, "HDR ${frames.size} frames ${out.cols()}x${out.rows()} $look: $clock")
                encoded.toArray()
            } finally {
                (frames + aligned + deghosted + listOf(fused, out, encoded, encodeParams)).distinct().forEach(Mat::release)
            }
        }

    /** Each frame's shift is independent, so they're computed in parallel (one AlignMTB per frame). */
    private suspend fun align(frames: List<Mat>, referenceIndex: Int, out: MutableList<Mat>) {
        val referenceGray = gray(frames[referenceIndex])
        try {
            out += coroutineScope {
                frames.mapIndexed { i, frame ->
                    async {
                        if (i == referenceIndex) return@async frame
                        val mtb = Photo.createAlignMTB()
                        val g = gray(frame)
                        val shift = mtb.calculateShift(referenceGray, g)
                        g.release()
                        Mat().also { mtb.shiftMat(frame, it, shift) }
                    }
                }.awaitAll()
            }
        } finally {
            referenceGray.release()
        }
    }

    /**
     * Suppresses moving-object ghosting in every non-reference bracket frame:
     * builds an Empirical Brightness Transfer Function (histogram CDF match) from EV0 -> frame,
     * detects pixels whose luminance disagrees with the exposure-predicted EV0 value (excluding
     * clipped sky/windows and crushed blacks where the bracket frame is genuinely needed), and
     * smoothly replaces those moving regions with exposure-matched EV0 pixels before Mertens fusion.
     */
    private suspend fun deghost(aligned: List<Mat>, referenceIndex: Int, out: MutableList<Mat>) {
        val ref = aligned[referenceIndex]
        val smallSize = Size(
            (ref.cols() * DEGHOST_SCALE).roundToInt().coerceAtLeast(64).toDouble(),
            (ref.rows() * DEGHOST_SCALE).roundToInt().coerceAtLeast(64).toDouble(),
        )
        val refSmall = Mat()
        val refSmallGray = Mat()
        val validMask = Mat()
        val lowMask = Mat()
        val highMask = Mat()
        try {
            Imgproc.resize(ref, refSmall, smallSize, 0.0, 0.0, Imgproc.INTER_AREA)
            Imgproc.cvtColor(refSmall, refSmallGray, Imgproc.COLOR_BGR2GRAY)
            // Only flag motion where EV0 itself holds valid (non-clipped, non-crushed) detail so
            // blown-out highlights and deep shadows still receive full bracket recovery.
            Core.compare(refSmallGray, Scalar(REF_SHADOW_GUARD), lowMask, Core.CMP_GT)
            Core.compare(refSmallGray, Scalar(REF_HIGHLIGHT_GUARD), highMask, Core.CMP_LT)
            Core.bitwise_and(lowMask, highMask, validMask)

            out += coroutineScope {
                aligned.mapIndexed { i, frame ->
                    async {
                        if (i == referenceIndex) return@async frame
                        deghostOne(ref, refSmall, refSmallGray, validMask, frame, smallSize)
                    }
                }.awaitAll()
            }
        } finally {
            listOf(refSmall, refSmallGray, validMask, lowMask, highMask).forEach(Mat::release)
        }
    }

    private fun deghostOne(
        refFull: Mat,
        refSmall: Mat,
        refSmallGray: Mat,
        validMask: Mat,
        frameFull: Mat,
        smallSize: Size,
    ): Mat {
        val frmSmall = Mat()
        val frmSmallGray = Mat()
        val expectedGray = Mat()
        val diff = Mat()
        val maskSmall = Mat()
        val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(7.0, 7.0))
        val btfGrayLut = Mat(1, 256, CvType.CV_8UC1)
        val refChannels = ArrayList<Mat>(3)
        val frmChannels = ArrayList<Mat>(3)
        val refFullCh = ArrayList<Mat>(3)
        val frmFullCh = ArrayList<Mat>(3)
        val outFullCh = ArrayList<Mat>(3)
        val maskFull = Mat()
        val maskF = Mat()
        val invMaskF = Mat()
        val tmpA = Mat()
        val tmpB = Mat()
        val tonedCh = Mat()
        val chLut = Mat(1, 256, CvType.CV_8UC1)
        try {
            Imgproc.resize(frameFull, frmSmall, smallSize, 0.0, 0.0, Imgproc.INTER_AREA)
            Imgproc.cvtColor(frmSmall, frmSmallGray, Imgproc.COLOR_BGR2GRAY)

            btfGrayLut.put(0, 0, buildBtfLut(refSmallGray, frmSmallGray))
            Core.LUT(refSmallGray, btfGrayLut, expectedGray)
            Core.absdiff(frmSmallGray, expectedGray, diff)

            // Soft ramp from DEGHOST_DIFF_LOW..DEGHOST_DIFF_HIGH -> 0..255, gated by validMask.
            val scale = 255.0 / (DEGHOST_DIFF_HIGH - DEGHOST_DIFF_LOW)
            diff.convertTo(maskSmall, CvType.CV_8UC1, scale, -DEGHOST_DIFF_LOW * scale)
            Core.bitwise_and(maskSmall, validMask, maskSmall)

            // Skip full-res blending completely if the scene was still (< 0.15% motion area).
            if (Core.mean(maskSmall).`val`[0] < 0.4) return frameFull

            // Expand and softly feather moving regions so edges melt cleanly with zero halo.
            Imgproc.dilate(maskSmall, maskSmall, kernel)
            Imgproc.GaussianBlur(maskSmall, maskSmall, Size(21.0, 21.0), 7.0)

            Imgproc.resize(maskSmall, maskFull, frameFull.size(), 0.0, 0.0, Imgproc.INTER_LINEAR)
            maskFull.convertTo(maskF, CvType.CV_32FC1, 1.0 / 255.0)
            maskF.convertTo(invMaskF, CvType.CV_32FC1, -1.0, 1.0)

            Core.split(refSmall, refChannels)
            Core.split(frmSmall, frmChannels)
            Core.split(refFull, refFullCh)
            Core.split(frameFull, frmFullCh)

            for (c in 0..2) {
                chLut.put(0, 0, buildBtfLut(refChannels[c], frmChannels[c]))
                Core.LUT(refFullCh[c], chLut, tonedCh)
                frmFullCh[c].convertTo(tmpA, CvType.CV_32FC1)
                tonedCh.convertTo(tmpB, CvType.CV_32FC1)
                Core.multiply(tmpA, invMaskF, tmpA)
                Core.multiply(tmpB, maskF, tmpB)
                Core.add(tmpA, tmpB, tmpA)
                val blended = Mat()
                tmpA.convertTo(blended, CvType.CV_8UC1)
                outFullCh.add(blended)
            }
            val result = Mat()
            Core.merge(outFullCh, result)
            return result
        } finally {
            listOf(
                frmSmall, frmSmallGray, expectedGray, diff, maskSmall, kernel, btfGrayLut,
                maskFull, maskF, invMaskF, tmpA, tmpB, tonedCh, chLut,
            ).forEach(Mat::release)
            refChannels.forEach(Mat::release)
            frmChannels.forEach(Mat::release)
            refFullCh.forEach(Mat::release)
            frmFullCh.forEach(Mat::release)
            outFullCh.forEach(Mat::release)
        }
    }

    /**
     * Builds a 256-entry monotonic Brightness Transfer Function mapping [src] intensity percentiles
     * onto [dst] intensity percentiles (CDF histogram matching).
     */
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
        Imgproc.resize(bgr, small, Size(bgr.cols() / 8.0, bgr.rows() / 8.0), 0.0, 0.0, Imgproc.INTER_AREA)
        val g = gray(small)
        val mean = Core.mean(g).`val`[0] / 255.0
        small.release()
        g.release()
        return mean
    }

    private fun gray(bgr: Mat) = Mat().also { Imgproc.cvtColor(bgr, it, Imgproc.COLOR_BGR2GRAY) }
}
