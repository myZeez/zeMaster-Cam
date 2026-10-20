package com.zeez.zecam.hdr

import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.withContext
import org.opencv.calib3d.Calib3d
import org.opencv.core.Core
import org.opencv.core.CvException
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.MatOfDouble
import org.opencv.core.MatOfInt
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.core.TermCriteria
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import org.opencv.video.Video
import kotlin.math.abs
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Multi-frame noise reduction at native resolution: a handheld burst is aligned to the
 * reference frame and averaged, which cuts random sensor noise without the detail loss of
 * single-frame noise reduction.
 *
 * Alignment: global phase correlation for a rough shift, ECC for the exact shift of a 5x5 grid
 * of patches, then a RANSAC homography over those patches (handles the perspective change of
 * tilted surfaces under hand motion, and ignores flat or moving patches).
 *
 * Merge: each aligned pixel is weighted by how closely it matches the reference, relative to
 * the measured noise level, so frame-to-frame noise is averaged away while moving objects
 * (large differences) keep the reference's pixels instead of ghosting.
 */
object MultiFrameDenoise {

    class Result(val jpeg: ByteArray, val framesUsed: Int, val noiseBefore: Double, val noiseAfter: Double) {
        val noiseReductionPercent: Int
            get() = if (noiseBefore <= 0) 0 else ((1 - noiseAfter / noiseBefore) * 100).roundToInt()
    }

    private const val TAG = "zeMaster"
    private const val TILE = 1024
    private const val TILE_MARGIN = 16
    private const val PHASE_CROP = 2048
    private const val NOISE_CROP = 1024
    private const val PATCH = 256
    private const val GRID = 5
    private const val MIN_INLIERS = 8
    private const val RANSAC_THRESHOLD_PX = 1.0
    private const val MATCH_BLUR_SIGMA = 1.5

    // Measured on a real static burst from this phone: 2-3x the single-frame noise keeps most of
    // the averaging (mean weight ~0.75) while differences from motion are far above it.
    private const val MATCH_THRESHOLD_SIGMAS = 2.5
    private const val SHARPEN_SIGMA = 1.0
    private const val SHARPEN_AMOUNT = 0.3

    suspend fun merge(jpegs: List<ByteArray>, referenceIndex: Int): Result = withContext(Dispatchers.Default) {
        OpenCv.ensureLoaded()
        val clock = StageClock()
        val frames = coroutineScope {
            jpegs.map { async { Imgcodecs.imdecode(MatOfByte(*it), Imgcodecs.IMREAD_COLOR) } }.awaitAll()
        }
        clock.mark("decode")

        val grays = coroutineScope { frames.map { async { gray(it) } }.awaitAll() }
        val homographies: List<Mat?>
        val noiseBefore: Double
        try {
            noiseBefore = noiseSigma(grays[referenceIndex])
            homographies = coroutineScope {
                grays.indices.map { i ->
                    async { if (i == referenceIndex) null else register(grays[referenceIndex], grays[i], i) }
                }.awaitAll()
            }
        } finally {
            grays.forEach(Mat::release)
        }
        clock.mark("register")

        val others = frames.indices.filter { homographies[it] != null }
        val threshold = maxOf(noiseBefore * MATCH_THRESHOLD_SIGMAS, 1.0 / 255)
        val w = frames[0].cols()
        val h = frames[0].rows()
        val out = Mat(h, w, CvType.CV_8UC3)
        val encoded = MatOfByte()
        try {
            coroutineScope {
                val tiles = (0 until h step TILE).flatMap { y -> (0 until w step TILE).map { x -> x to y } }
                tiles.map { (x, y) ->
                    async {
                        mergeTile(frames, referenceIndex, others, homographies, threshold, out,
                            x, y, min(TILE, w - x), min(TILE, h - y))
                    }
                }.awaitAll()
            }
            clock.mark("merge")
            val outGray = gray(out)
            val noiseAfter = noiseSigma(outGray)
            outGray.release()
            Imgcodecs.imencode(".jpg", out, encoded, MatOfInt(Imgcodecs.IMWRITE_JPEG_QUALITY, 95))
            clock.mark("encode")
            Log.d(
                TAG,
                "MFNR ${others.size + 1}/${frames.size} frames, noise %.2f -> %.2f levels: %s".format(
                    noiseBefore * 255, noiseAfter * 255, clock,
                ),
            )
            Result(encoded.toArray(), others.size + 1, noiseBefore, noiseAfter)
        } finally {
            frames.forEach(Mat::release)
            homographies.forEach { it?.release() }
            out.release()
            encoded.release()
        }
    }

    /** Returns H (3x3) with x_frame = H * x_ref, or null if the frame can't be aligned reliably. */
    private fun register(ref: Mat, frame: Mat, index: Int): Mat? {
        val guess = phaseShift(ref, frame)
        val src = ArrayList<Point>()
        val dst = ArrayList<Point>()
        val criteria = TermCriteria(TermCriteria.COUNT + TermCriteria.EPS, 60, 1e-5)
        val w = ref.cols()
        val h = ref.rows()
        for (gy in 0 until GRID) {
            for (gx in 0 until GRID) {
                val cx = PATCH + gx * (w - 2 * PATCH) / (GRID - 1)
                val cy = PATCH + gy * (h - 2 * PATCH) / (GRID - 1)
                val rect = Rect(cx - PATCH / 2, cy - PATCH / 2, PATCH, PATCH)
                val rp = toFloat(ref.submat(rect))
                val fp = toFloat(frame.submat(rect))
                val warp = Mat.eye(2, 3, CvType.CV_32F).apply {
                    put(0, 2, guess.x)
                    put(1, 2, guess.y)
                }
                try {
                    if (!hasTexture(rp)) continue
                    Video.findTransformECC(rp, fp, warp, Video.MOTION_TRANSLATION, criteria, Mat(), 5)
                    src += Point(cx.toDouble(), cy.toDouble())
                    dst += Point(cx + warp.get(0, 2)[0], cy + warp.get(1, 2)[0])
                } catch (e: CvException) {
                    // ECC didn't converge on this patch; RANSAC works with the rest.
                } finally {
                    rp.release()
                    fp.release()
                    warp.release()
                }
            }
        }
        if (src.size < MIN_INLIERS) {
            Log.d(TAG, "MFNR frame $index skipped: only ${src.size} usable patches")
            return null
        }

        val mask = Mat()
        val homography = Calib3d.findHomography(
            MatOfPoint2f(*src.toTypedArray()), MatOfPoint2f(*dst.toTypedArray()),
            Calib3d.RANSAC, RANSAC_THRESHOLD_PX, mask,
        )
        val inliers = if (mask.empty()) 0 else Core.countNonZero(mask)
        mask.release()
        if (homography.empty() || inliers < MIN_INLIERS) {
            Log.d(TAG, "MFNR frame $index skipped: $inliers/${src.size} inliers")
            homography.release()
            return null
        }
        Log.d(
            TAG,
            "MFNR frame $index: shift (%.2f, %.2f) px, %d/%d inliers".format(
                homography.get(0, 2)[0], homography.get(1, 2)[0], inliers, src.size,
            ),
        )
        return homography
    }

    private fun mergeTile(
        frames: List<Mat>,
        referenceIndex: Int,
        others: List<Int>,
        homographies: List<Mat?>,
        threshold: Double,
        out: Mat,
        x: Int,
        y: Int,
        w: Int,
        h: Int,
    ) {
        // Work with a margin so blurs and sharpening see real neighbours at tile edges.
        val ex0 = maxOf(0, x - TILE_MARGIN)
        val ey0 = maxOf(0, y - TILE_MARGIN)
        val ew = min(out.cols(), x + w + TILE_MARGIN) - ex0
        val eh = min(out.rows(), y + h + TILE_MARGIN) - ey0
        val size = Size(ew.toDouble(), eh.toDouble())
        val region = Rect(ex0, ey0, ew, eh)

        val acc = Mat()
        val refLuma = Mat()
        val weightSum = Mat.ones(eh, ew, CvType.CV_32F)
        val aligned8 = Mat()
        val aligned = Mat()
        val luma = Mat()
        val weight = Mat()
        val weight3 = Mat()
        val tileToRef = Mat.eye(3, 3, CvType.CV_64F).apply {
            put(0, 2, ex0.toDouble())
            put(1, 2, ey0.toDouble())
        }
        val toFrame = Mat()
        val blur = Mat()
        val tile8 = Mat()
        try {
            val refTile = frames[referenceIndex].submat(region)
            refTile.convertTo(acc, CvType.CV_32FC3, 1.0 / 255)
            refTile.release()
            matchLuma(acc, refLuma)

            for (k in others) {
                // x_frame = H * (tile pixel + tile origin)
                Core.gemm(homographies[k]!!, tileToRef, 1.0, Mat(), 0.0, toFrame)
                Imgproc.warpPerspective(
                    frames[k], aligned8, toFrame, size,
                    Imgproc.INTER_CUBIC + Imgproc.WARP_INVERSE_MAP, Core.BORDER_REFLECT,
                )
                aligned8.convertTo(aligned, CvType.CV_32FC3, 1.0 / 255)
                matchLuma(aligned, luma)

                // weight = exp(-(|ref - frame| / threshold)^2)
                Core.absdiff(refLuma, luma, weight)
                Core.multiply(weight, Scalar(1.0 / threshold), weight)
                Core.multiply(weight, weight, weight, -1.0)
                Core.exp(weight, weight)

                Core.add(weightSum, weight, weightSum)
                Core.merge(listOf(weight, weight, weight), weight3)
                Core.multiply(aligned, weight3, aligned)
                Core.add(acc, aligned, acc)
            }
            Core.merge(listOf(weightSum, weightSum, weightSum), weight3)
            Core.divide(acc, weight3, acc)

            // The burst is shot with the ISP's sharpening off; restore a light touch of it.
            Imgproc.GaussianBlur(acc, blur, Size(0.0, 0.0), SHARPEN_SIGMA)
            Core.addWeighted(acc, 1 + SHARPEN_AMOUNT, blur, -SHARPEN_AMOUNT, 0.0, acc)
            acc.convertTo(tile8, CvType.CV_8UC3, 255.0)
            val inner = tile8.submat(Rect(x - ex0, y - ey0, w, h))
            inner.copyTo(out.submat(Rect(x, y, w, h)))
            inner.release()
        } finally {
            listOf(acc, refLuma, weightSum, aligned8, aligned, luma, weight, weight3, tileToRef, toFrame, blur, tile8)
                .forEach(Mat::release)
        }
    }

    /** Smoothed luma used only to decide how well two frames agree. */
    private fun matchLuma(bgr: Mat, dst: Mat) {
        Imgproc.cvtColor(bgr, dst, Imgproc.COLOR_BGR2GRAY)
        Imgproc.GaussianBlur(dst, dst, Size(0.0, 0.0), MATCH_BLUR_SIGMA)
    }

    /** Robust noise estimate (0..1 scale): MAD of a fine high-pass over a centre crop. */
    private fun noiseSigma(gray8: Mat): Double {
        val size = min(NOISE_CROP, min(gray8.cols(), gray8.rows()))
        val rect = Rect((gray8.cols() - size) / 2, (gray8.rows() - size) / 2, size, size)
        val crop = toFloat(gray8.submat(rect))
        val blurred = Mat()
        Imgproc.GaussianBlur(crop, blurred, Size(0.0, 0.0), 1.0)
        Core.subtract(crop, blurred, crop)
        val values = FloatArray(size * size)
        crop.get(0, 0, values)
        crop.release()
        blurred.release()
        for (i in values.indices) values[i] = abs(values[i])
        values.sort()
        return 1.4826 * values[values.size / 2]
    }

    private fun phaseShift(ref: Mat, frame: Mat): Point {
        val size = min(PHASE_CROP, min(ref.cols(), ref.rows()))
        val rect = Rect((ref.cols() - size) / 2, (ref.rows() - size) / 2, size, size)
        val a = toFloat(ref.submat(rect))
        val b = toFloat(frame.submat(rect))
        val window = Mat()
        Imgproc.createHanningWindow(window, Size(size.toDouble(), size.toDouble()), CvType.CV_32F)
        try {
            return Imgproc.phaseCorrelate(a, b, window)
        } finally {
            a.release()
            b.release()
            window.release()
        }
    }

    private fun hasTexture(patch: Mat): Boolean {
        val lap = Mat()
        val mean = MatOfDouble()
        val std = MatOfDouble()
        Imgproc.Laplacian(patch, lap, CvType.CV_32F)
        Core.meanStdDev(lap, mean, std)
        val variance = std.get(0, 0)[0].let { it * it }
        lap.release()
        mean.release()
        std.release()
        return variance > 1e-5
    }

    private fun gray(bgr: Mat) = Mat().also { Imgproc.cvtColor(bgr, it, Imgproc.COLOR_BGR2GRAY) }

    private fun toFloat(gray8: Mat) = Mat().also { gray8.convertTo(it, CvType.CV_32F, 1.0 / 255.0) }
}
