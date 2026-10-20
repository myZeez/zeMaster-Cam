package com.zeez.zecam.hdr

import android.os.SystemClock
import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.withContext
import org.opencv.android.OpenCVLoader
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.MatOfInt
import org.opencv.core.Size
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import org.opencv.photo.Photo
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.roundToInt

/**
 * Merges an exposure bracket into one image: each frame is shifted onto the reference with
 * median-threshold-bitmap alignment (insensitive to brightness differences), then blended
 * with Mertens exposure fusion, which picks the well-exposed, detailed parts of each frame
 * without a separate tone-mapping step.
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
    private val openCvReady by lazy { OpenCVLoader.initLocal() }

    /** [jpegs] must share one size; [referenceIndex] is the frame the others align to. */
    suspend fun merge(jpegs: List<ByteArray>, referenceIndex: Int, look: Look): ByteArray =
        withContext(Dispatchers.Default) {
            check(openCvReady) { "OpenCV gagal dimuat" }
            val clock = StageClock()
            val frames = coroutineScope {
                jpegs.map { async { Imgcodecs.imdecode(MatOfByte(*it), Imgcodecs.IMREAD_COLOR) } }.awaitAll()
            }
            clock.mark("decode")

            val aligned = ArrayList<Mat>(frames.size)
            val fused = Mat()
            val out = Mat()
            val encoded = MatOfByte()
            try {
                align(frames, referenceIndex, aligned)
                clock.mark("align")
                // OpenCV defaults exposure weight to 0, which lets the darkest frame win in the
                // shadows; Mertens' paper weights contrast, saturation and exposedness equally.
                Photo.createMergeMertens(1f, 1f, 1f).process(aligned, fused)
                fused.convertTo(out, CvType.CV_8UC3, 255.0)
                clock.mark("fuse")
                if (look == Look.NATURAL) matchBrightness(out, frames[referenceIndex])
                clock.mark("tone")
                Imgcodecs.imencode(".jpg", out, encoded, MatOfInt(Imgcodecs.IMWRITE_JPEG_QUALITY, 95))
                clock.mark("encode")
                Log.d(TAG, "HDR ${frames.size} frames ${out.cols()}x${out.rows()} $look: $clock")
                encoded.toArray()
            } finally {
                (frames + aligned + listOf(fused, out, encoded)).distinct().forEach(Mat::release)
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

    private class StageClock {
        private var last = SystemClock.elapsedRealtime()
        private val stages = StringBuilder()

        fun mark(name: String) {
            val now = SystemClock.elapsedRealtime()
            stages.append(name).append(' ').append(now - last).append("ms ")
            last = now
        }

        override fun toString() = stages.toString().trim()
    }
}
