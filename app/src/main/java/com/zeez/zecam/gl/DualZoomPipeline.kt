package com.zeez.zecam.gl

import android.graphics.Bitmap
import android.opengl.EGLSurface
import android.opengl.GLES30
import android.opengl.GLUtils
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.Process
import android.util.Log
import android.util.Size
import android.view.Choreographer
import android.view.Surface
import com.zeez.zecam.camera.VideoTelemetry
import com.zeez.zecam.hdr.OpenCv
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.imgproc.Imgproc
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors
import java.util.concurrent.FutureTask
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.pow

/**
 * Zoom from two neighbouring lenses streaming at the same time (ultra-wide + main, or main +
 * tele, straight from their physical cameras), drawn by the GPU. The HAL never switches lenses,
 * so none of its switch artefacts happen (a 100-400 ms stall, the new lens arriving late, the
 * picture jumping sideways by 5-15% from parallax, another exposure and colour).
 *
 * Within a pair, up to the narrower lens's stop the picture is the wider lens zoomed digitally;
 * from there the narrower one. Both are live, so a few times a second the narrower one is
 * compared with the wider one cropped to its view (phase correlation and mean colour of small
 * copies). As the zoom rises the wide crop is moved and tinted step by step onto that, so by the
 * switch the two pictures already match and the crossfade between them ([SWITCH_START]..1 of the
 * stop) shows nothing.
 *
 * The HAL streams one pair at a time (all three sensors, or UW + tele, abort), so the camera
 * changes pair ([setPair]) where the picture is the lens both pairs share (1x): its last frame
 * stays up until the new session delivers.
 *
 * [streamSize]: every lens's stream size (sensor orientation). [outputSize]: the encoder's.
 * [stops]: each lens's zoom ratio (where it shows its own full view), widest first.
 */
class DualZoomPipeline(
    streamSize: Size,
    private val outputSize: Size,
    private val sensorOrientation: Int,
    private val stops: List<Float>,
    private val targetFps: Int = 30,
    private val telemetry: VideoTelemetry? = null,
    private val gyroStabilizer: GyroStabilizer? = null,
    private val onHdrEvRequest: ((Float) -> Unit)? = null,
) : FramePipeline {
    private val isDual = stops.size >= 2
    private val encodeIntervalNs = 1_000_000_000L / targetFps.coerceAtLeast(1)
    private val encodeSlackNs = if (targetFps >= 60) 3_000_000L else 6_000_000L
    private val stallNs = if (targetFps >= 60) 24_000_000L else 45_000_000L
    private val fastTnrMode = targetFps >= 60
    // Urgent display priority keeps the render loop on the big CPU cores (e.g. Dimensity 9400).
    private val thread = HandlerThread("DualZoomGL", Process.THREAD_PRIORITY_URGENT_DISPLAY).apply { start() }
    private val handler = Handler(thread.looper)
    private val mainHandler = Handler(Looper.getMainLooper())
    // Runs luma conversion + OpenCV phaseCorrelate off the GL thread so rendering never stalls.
    private val alignExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "DualZoomAlign").apply { priority = Thread.NORM_PRIORITY }
    }
    private val alignInFlight = AtomicBoolean(false)

    private lateinit var egl: EglCore
    private lateinit var choreographer: Choreographer
    private val inputs = stops.map { CameraInput(streamSize, sensorOrientation) }

    /** Where the camera sends lens [index]'s frames. */
    fun surface(index: Int): Surface = inputs[index].surface

    // The pair streaming: lenses pair and pair + 1.
    @Volatile
    private var pair = 0
    private val wide get() = inputs[pair]
    private val tele get() = inputs[pair + 1]
    private val wideStop get() = stops[pair]
    private val teleStop get() = stops[pair + 1]
    // Frame counts when the pair changed; a lens is live again once past its mark.
    private val pairMarks = LongArray(stops.size)
    // Whether each lens's upright texture holds a current-session frame (stale lenses from a
    // previous switch are marked false until they deliver a new frame).
    private val hasFreshFrame = BooleanArray(stops.size)
    private var onPairLive: (() -> Unit)? = null
    // If the target tele lens becomes live after zoom already passed SWITCH_START, fade it in
    // smoothly over LATE_TELE_FADE_NS instead of popping.
    private var lateTeleFadePair = -1
    private var lateTeleFadeStartNs = 0L
    // If zooming down into a wider lens (e.g. 5x -> 0.6x) and the wide lens wakes up slightly
    // after zoom passed 1x, smoothly glide visual zoom from the held stop to displayZoom instead
    // of snapping in one frame.
    private var heldWideStop = 0f
    private var lateWideGlideStartNs = 0L
    private var lateWideGlideFrom = 0f

    private var previewEgl: EGLSurface? = null
    private var previewSize = Size(1, 1)
    private var encoderEgl: EGLSurface? = null
    private var copyProgram: OesCopyProgram? = null
    private var compositeProgram = 0
    private var aPosLoc = -1
    private var uWideLoc = -1
    private var uTeleLoc = -1
    private var uWideKLoc = -1
    private var uWideShiftLoc = -1
    private var uWideGainLoc = -1
    private var uTeleKLoc = -1
    private var uTeleShiftLoc = -1
    private var uTeleGainLoc = -1
    private var uTeleMixLoc = -1
    private var uOutLoc = -1

    // Multi-pass GPU Smart HDR + Variance-Clamped Temporal Noise Reduction + Telemetry HUD burn-in.
    private val uprightOutputSize = if (sensorOrientation % 180 == 0) outputSize else Size(outputSize.height, outputSize.width)
    private val compTarget = GlTarget()
    private val tnrTargets = arrayOf(GlTarget(), GlTarget())
    private val illumA = GlTarget()
    private val illumB = GlTarget()
    private var tnrIndex = 0
    private var tnrHasPrev = false
    private var lastTnrZoom = 0f
    private var hdrTnrProgram = 0
    private var hdrAPosLoc = -1
    private var hdrUCurLoc = -1
    private var hdrUPrevLoc = -1
    private var hdrUHasPrevLoc = -1
    private var hdrUFastModeLoc = -1
    private var illumProgram = 0
    private var illumAPosLoc = -1
    private var illumUTexLoc = -1
    private var illumUDirLoc = -1
    private var illumULumaPassLoc = -1
    private var blitProgram = 0
    private var blitAPosLoc = -1
    private var blitUTexLoc = -1
    private var blitUIllumLoc = -1
    private var blitUOutLoc = -1
    private var blitUHudLoc = -1
    private var blitUShowHudLoc = -1
    private var blitUHdrOnLoc = -1
    private var blitUEvPullLoc = -1
    private var blitUShadowLiftLoc = -1
    private var blitUHiCompressLoc = -1
    private var blitUFaceRectLoc = -1
    private var blitUFaceWeightLoc = -1
    private var blitUEisShiftStartLoc = -1
    private var blitUEisShiftEndLoc = -1
    private var blitUEisRotStartLoc = -1
    private var blitUEisRotEndLoc = -1
    private var blitUEisScaleLoc = -1
    private var blitUEisAspectLoc = -1
    private val eisSample = floatArrayOf(0f, 0f, 0f, 0f, 1f, 0f, 1f, 0f, 1f)
    private val readoutNs = if (targetFps >= 60) 6_000_000L else 10_000_000L
    private val uprightAspect = uprightOutputSize.width.toFloat() / uprightOutputSize.height.coerceAtLeast(1).toFloat()
    private var hudTexture = 0
    private val hudBitmap = Bitmap.createBitmap(VideoTelemetry.HUD_W, VideoTelemetry.HUD_H, Bitmap.Config.ARGB_8888)
    private var lastHudUploadNs = 0L

    // Closed-loop ETTR highlight-protection EV pull (<= 0 stops) + temporally smoothed GPU tone params.
    @Volatile private var ettrEvPull = 0f
    @Volatile private var smoothEvPull = 0f
    @Volatile private var smoothShadowLift = 0.34f
    @Volatile private var smoothHiCompress = 0.28f

    // Hardware Face Detection (ISP/NPU) semantic target in upright UV coordinates, smoothed over time.
    @Volatile private var targetFaceDetected = false
    @Volatile private var targetFaceU = 0.5f
    @Volatile private var targetFaceV = 0.5f
    @Volatile private var targetFaceRu = 0.18f
    @Volatile private var targetFaceRv = 0.22f
    private var smoothFaceWeight = 0f
    private var smoothFaceU = 0.5f
    private var smoothFaceV = 0.5f
    private var smoothFaceRu = 0.18f
    private var smoothFaceRv = 0.22f
    private val lumaSmall = GlTarget()
    private val lumaBytes = ByteArray(SMALL_W * SMALL_H * 4)
    private val lumaHist = IntArray(256)
    private val lumaInFlight = AtomicBoolean(false)
    private var lumaFrameCounter = 0L

    private val sensorMat3 = toSensorMat3(sensorOrientation)
    // Index of the 1x main lens in [stops]: both 0.6x (wide) and 5x (tele) are centered onto it.
    private val mainIndex = stops.indexOfFirst { it >= 0.99f }.coerceIn(0, stops.lastIndex)

    @Volatile
    private var hdrNrEnabled = false

    @Volatile
    private var displayZoom: Float? = null
    @Volatile
    private var renderedZoom = 0f
    private val tickScheduled = AtomicBoolean(false)

    // Per pair: where the tele has the scene relative to the wide lens cropped to the tele's view
    // (picture units at teleStop), the exact optical magnification correction (scaleFix), and the
    // RGB gains that make the two lenses match smoothly across the crossfade.
    private class Alignment {
        var shiftX = 0f
        var shiftY = 0f
        // Optical scale factor: trueTeleZoom / nominalTeleZoom (e.g. 0.96 if 5x lens is really 4.8x).
        var scaleFix = 1f
        var scaleCalibrated = false
        val gain = floatArrayOf(1f, 1f, 1f)
        var aligned = false
        var needsRefresh = true
    }
    private val alignments = List((stops.size - 1).coerceAtLeast(0)) { Alignment() }
    private val refSmall = GlTarget()
    private val teleSmall = GlTarget()
    private val readback = ByteBuffer.allocateDirect(SMALL_W * SMALL_H * 4).order(ByteOrder.nativeOrder())
    private val refBytes = ByteArray(SMALL_W * SMALL_H * 4)
    private val teleBytes = ByteArray(SMALL_W * SMALL_H * 4)
    private val luma = FloatArray(SMALL_W * SMALL_H)
    private val means = FloatArray(3)
    private val wideMeans = FloatArray(3)
    private val phaseResponse = DoubleArray(1)
    private val renderLayers = Layers()
    private val alignLayers = Layers()
    private var refMat: Mat? = null
    private var teleMat: Mat? = null
    private var scaledMat: Mat? = null
    private var window: Mat? = null

    // Output clock, as in LensBlendPipeline: buffer timestamps (monotonic), carried forward in
    // real time when the display clock draws.
    private var lastOutNs = 0L
    private var lastOutWallNs = 0L
    private var lastEncodedNs = 0L
    private var lastWideWallNs = 0L

    private val tick: Choreographer.FrameCallback = Choreographer.FrameCallback {
        val now = System.nanoTime()
        val zoomMoved = displayZoom != renderedZoom
        val lateFading = lateTeleFadePair >= 0 && now - lateTeleFadeStartNs < LATE_TELE_FADE_NS
        val lateGliding = lateWideGlideStartNs != 0L
        val stalled = now - lastWideWallNs > stallNs
        if (lastOutNs != 0L && (zoomMoved || lateFading || lateGliding || (encoderEgl != null && stalled))) {
            render(fromCamera = false, preview = zoomMoved || lateFading || lateGliding)
        }
        if (displayZoom != renderedZoom || lateFading || lateWideGlideStartNs != 0L || encoderEgl != null) {
            choreographer.postFrameCallback(tick)
        } else {
            tickScheduled.set(false)
            // Re-check after clearing the flag in case setDisplayZoom ran concurrently.
            if (displayZoom != renderedZoom && tickScheduled.compareAndSet(false, true)) {
                choreographer.postFrameCallback(tick)
            }
        }
    }

    private fun startTicking() {
        if (!::choreographer.isInitialized) return
        if (tickScheduled.compareAndSet(false, true)) {
            if (Thread.currentThread() === thread) {
                choreographer.postFrameCallback(tick)
            } else {
                handler.post {
                    if (::choreographer.isInitialized && previewEgl != null) {
                        choreographer.postFrameCallback(tick)
                    } else {
                        tickScheduled.set(false)
                    }
                }
            }
        }
    }

    /** Sets up GL and starts drawing into [preview] ([size] = its buffer size, upright). */
    fun start(preview: Surface, size: Size) = onGl {
        egl = EglCore()
        choreographer = Choreographer.getInstance()
        copyProgram = OesCopyProgram()
        compositeProgram = glProgram(QUAD_VERTEX, COMPOSITE_FRAGMENT)
        aPosLoc = GLES30.glGetAttribLocation(compositeProgram, "aPos")
        uWideLoc = GLES30.glGetUniformLocation(compositeProgram, "uWide")
        uTeleLoc = GLES30.glGetUniformLocation(compositeProgram, "uTele")
        uWideKLoc = GLES30.glGetUniformLocation(compositeProgram, "uWideK")
        uWideShiftLoc = GLES30.glGetUniformLocation(compositeProgram, "uWideShift")
        uWideGainLoc = GLES30.glGetUniformLocation(compositeProgram, "uWideGain")
        uTeleKLoc = GLES30.glGetUniformLocation(compositeProgram, "uTeleK")
        uTeleShiftLoc = GLES30.glGetUniformLocation(compositeProgram, "uTeleShift")
        uTeleGainLoc = GLES30.glGetUniformLocation(compositeProgram, "uTeleGain")
        uTeleMixLoc = GLES30.glGetUniformLocation(compositeProgram, "uTeleMix")
        uOutLoc = GLES30.glGetUniformLocation(compositeProgram, "uOut")

        hdrTnrProgram = glProgram(QUAD_VERTEX, HDR_TNR_FRAGMENT)
        hdrAPosLoc = GLES30.glGetAttribLocation(hdrTnrProgram, "aPos")
        hdrUCurLoc = GLES30.glGetUniformLocation(hdrTnrProgram, "uCur")
        hdrUPrevLoc = GLES30.glGetUniformLocation(hdrTnrProgram, "uPrev")
        hdrUHasPrevLoc = GLES30.glGetUniformLocation(hdrTnrProgram, "uHasPrev")
        hdrUFastModeLoc = GLES30.glGetUniformLocation(hdrTnrProgram, "uFastMode")

        illumProgram = glProgram(QUAD_VERTEX, ILLUM_BLUR_FRAGMENT)
        illumAPosLoc = GLES30.glGetAttribLocation(illumProgram, "aPos")
        illumUTexLoc = GLES30.glGetUniformLocation(illumProgram, "uTex")
        illumUDirLoc = GLES30.glGetUniformLocation(illumProgram, "uDir")
        illumULumaPassLoc = GLES30.glGetUniformLocation(illumProgram, "uLumaPass")

        blitProgram = glProgram(QUAD_VERTEX, BLIT_HUD_FRAGMENT)
        blitAPosLoc = GLES30.glGetAttribLocation(blitProgram, "aPos")
        blitUTexLoc = GLES30.glGetUniformLocation(blitProgram, "uTex")
        blitUIllumLoc = GLES30.glGetUniformLocation(blitProgram, "uIllum")
        blitUOutLoc = GLES30.glGetUniformLocation(blitProgram, "uOut")
        blitUHudLoc = GLES30.glGetUniformLocation(blitProgram, "uHud")
        blitUShowHudLoc = GLES30.glGetUniformLocation(blitProgram, "uShowHud")
        blitUHdrOnLoc = GLES30.glGetUniformLocation(blitProgram, "uHdrOn")
        blitUEvPullLoc = GLES30.glGetUniformLocation(blitProgram, "uEvPull")
        blitUShadowLiftLoc = GLES30.glGetUniformLocation(blitProgram, "uShadowLift")
        blitUHiCompressLoc = GLES30.glGetUniformLocation(blitProgram, "uHiCompress")
        blitUFaceRectLoc = GLES30.glGetUniformLocation(blitProgram, "uFaceRect")
        blitUFaceWeightLoc = GLES30.glGetUniformLocation(blitProgram, "uFaceWeight")
        blitUEisShiftStartLoc = GLES30.glGetUniformLocation(blitProgram, "uEisShiftStart")
        blitUEisShiftEndLoc = GLES30.glGetUniformLocation(blitProgram, "uEisShiftEnd")
        blitUEisRotStartLoc = GLES30.glGetUniformLocation(blitProgram, "uEisRotStart")
        blitUEisRotEndLoc = GLES30.glGetUniformLocation(blitProgram, "uEisRotEnd")
        blitUEisScaleLoc = GLES30.glGetUniformLocation(blitProgram, "uEisScale")
        blitUEisAspectLoc = GLES30.glGetUniformLocation(blitProgram, "uEisAspect")

        if (isDual) compTarget.allocate(uprightOutputSize)
        tnrTargets.forEach { it.allocate(uprightOutputSize) }
        illumA.allocate(ILLUM_SIZE)
        illumB.allocate(ILLUM_SIZE)
        lumaSmall.allocate(SMALL)
        hudTexture = IntArray(1).also { GLES30.glGenTextures(1, it, 0) }[0]
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, hudTexture)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        GLUtils.texImage2D(GLES30.GL_TEXTURE_2D, 0, hudBitmap, 0)

        inputs.forEachIndexed { i, input -> input.setup(handler) { onFrame(i) } }
        if (isDual) {
            refSmall.allocate(SMALL)
            teleSmall.allocate(SMALL)
            runCatching {
                OpenCv.ensureLoaded()
                refMat = Mat(SMALL_H, SMALL_W, CvType.CV_32F)
                teleMat = Mat(SMALL_H, SMALL_W, CvType.CV_32F)
                scaledMat = Mat(SMALL_H, SMALL_W, CvType.CV_32F)
                window = Mat().also { Imgproc.createHanningWindow(it, org.opencv.core.Size(SMALL_W.toDouble(), SMALL_H.toDouble()), CvType.CV_32F) }
            }.onFailure { Log.w(TAG, "No tele alignment", it) }
        }
        previewEgl = egl.createWindowSurface(preview)
        previewSize = size
    }

    override fun setDisplayZoom(zoom: Float) {
        displayZoom = zoom
        if (zoom != renderedZoom) startTicking()
    }

    /** Enables or disables real-time GPU Local Smart HDR + ETTR + variance-clamped temporal NR. */
    fun setHdrNrEnabled(enabled: Boolean) {
        hdrNrEnabled = enabled
        telemetry?.gpuHdrNr = enabled
        if (!enabled) {
            ettrEvPull = 0f
            smoothEvPull = 0f
            telemetry?.evPull = 0f
            onHdrEvRequest?.invoke(0f)
        }
        handler.post { tnrHasPrev = false }
    }

    /**
     * Updates the hardware-detected human face box (normalized sensor active-array coordinates 0..1)
     * for semantic portrait relighting & skin-tone protection in Smart HDR.
     */
    fun onFaceDetected(detected: Boolean, sensorCx: Float, sensorCy: Float, sensorRx: Float, sensorRy: Float) {
        targetFaceDetected = detected
        if (!detected) return
        val deg = (sensorOrientation % 360 + 360) % 360
        val u: Float
        val v: Float
        val ru: Float
        val rv: Float
        when (deg) {
            90 -> {
                u = 1f - sensorCy
                v = 1f - sensorCx
                ru = sensorRy
                rv = sensorRx
            }
            270 -> {
                u = sensorCy
                v = sensorCx
                ru = sensorRy
                rv = sensorRx
            }
            180 -> {
                u = 1f - sensorCx
                v = sensorCy
                ru = sensorRx
                rv = sensorRy
            }
            else -> {
                u = sensorCx
                v = 1f - sensorCy
                ru = sensorRx
                rv = sensorRy
            }
        }
        targetFaceU = u.coerceIn(0f, 1f)
        targetFaceV = v.coerceIn(0f, 1f)
        targetFaceRu = ru.coerceIn(0.06f, 0.45f)
        targetFaceRv = rv.coerceIn(0.08f, 0.55f)
    }

    /**
     * Streams lenses [index] and [index] + 1 from now on (call it before the camera moves to
     * them). Lenses from the outgoing pair keep their last frames so an in-flight zoom animation
     * can keep gliding across 1x while the new lens wakes up. [onLive] runs on the main thread
     * once both lenses of the new pair have sent a frame since.
     *
     * Non-blocking: posts to the GL thread so the UI thread never stalls waiting for GL.
     */
    fun setPair(index: Int, onLive: () -> Unit) {
        if (!isDual) {
            mainHandler.post(onLive)
            return
        }
        handler.post {
            val oldPair = pair
            val hadFrames = inputs.any { it.frames > 0 }
            pair = index
            inputs.forEachIndexed { i, input -> pairMarks[i] = input.frames }
            if (hadFrames && index != oldPair) {
                // Only the newly activated lens (not in the outgoing pair) is stale until its first frame.
                for (i in inputs.indices) {
                    if (i != oldPair && i != oldPair + 1) hasFreshFrame[i] = false
                }
            }
            alignments[index].needsRefresh = true
            lateTeleFadePair = -1
            onPairLive = onLive
        }
    }

    override fun startEncoding(encoder: Surface) = onGl {
        encoderEgl = egl.createWindowSurface(encoder)
        lastEncodedNs = 0L
        startTicking()
    }

    override fun stopEncoding() = onGl {
        encoderEgl?.let(egl::releaseSurface)
        encoderEgl = null
    }

    override fun release() {
        alignExecutor.shutdown()
        runCatching {
            alignExecutor.awaitTermination(200, java.util.concurrent.TimeUnit.MILLISECONDS)
        }
        runCatching {
            onGl {
                tickScheduled.set(false)
                if (::choreographer.isInitialized) choreographer.removeFrameCallback(tick)
                if (::egl.isInitialized) {
                    encoderEgl?.let(egl::releaseSurface)
                    previewEgl?.let(egl::releaseSurface)
                }
                encoderEgl = null
                previewEgl = null
                inputs.forEach { it.release() }
                refSmall.release()
                teleSmall.release()
                lumaSmall.release()
                illumA.release()
                illumB.release()
                compTarget.release()
                tnrTargets.forEach { it.release() }
                if (hudTexture != 0) {
                    GLES30.glDeleteTextures(1, intArrayOf(hudTexture), 0)
                    hudTexture = 0
                }
                listOfNotNull(refMat, teleMat, scaledMat, window).forEach { it.release() }
                copyProgram?.release()
                copyProgram = null
                if (compositeProgram != 0) {
                    GLES30.glDeleteProgram(compositeProgram)
                    compositeProgram = 0
                }
                if (hdrTnrProgram != 0) {
                    GLES30.glDeleteProgram(hdrTnrProgram)
                    hdrTnrProgram = 0
                }
                if (illumProgram != 0) {
                    GLES30.glDeleteProgram(illumProgram)
                    illumProgram = 0
                }
                if (blitProgram != 0) {
                    GLES30.glDeleteProgram(blitProgram)
                    blitProgram = 0
                }
                if (::egl.isInitialized) egl.release()
                if (!hudBitmap.isRecycled) hudBitmap.recycle()
            }
        }.onFailure { Log.w(TAG, "Dual pipeline release failed", it) }
        thread.quitSafely()
    }

    private fun onFrame(index: Int) {
        val preview = previewEgl ?: return
        val copy = copyProgram ?: return
        egl.makeCurrent(preview)
        inputs[index].update(copy)
        val wasFresh = hasFreshFrame[index]
        hasFreshFrame[index] = true
        if (!isDual) {
            lastWideWallNs = System.nanoTime()
            render(fromCamera = true, preview = true)
            return
        }
        val switchStart = switchStartFor(pair)
        if (!wasFresh) {
            if (index == pair + 1) {
                val z = displayZoom ?: stops[pair]
                if (z > stops[index] * switchStart) {
                    lateTeleFadePair = pair
                    lateTeleFadeStartNs = System.nanoTime()
                    startTicking()
                }
            } else if (index == pair && heldWideStop > 0f) {
                // Wide lens (e.g. 0.6x) just arrived after zoom passed 1x: glide smoothly instead of snapping.
                lateWideGlideFrom = heldWideStop
                lateWideGlideStartNs = System.nanoTime()
                heldWideStop = 0f
                startTicking()
            }
        }
        val live = isLive(pair) && isLive(pair + 1)
        if (live) {
            onPairLive?.let { callback -> mainHandler.post { callback() } }
            onPairLive = null
        }
        // The pair's wide lens paces the picture; the others only refresh their frame.
        if (index != pair) return
        lastWideWallNs = System.nanoTime()
        val zoomSteady = displayZoom == renderedZoom && lateWideGlideStartNs == 0L
        val curZoom = displayZoom ?: stops[pair]
        val a = alignments[pair]
        // Freeze position alignment once settled on 5x tele (zero "kedut-kedut"), while keeping
        // alignment fresh on 1x (where wShift is 0 so updates are invisible) right before zooming in.
        val settledOnTele = pair >= mainIndex && curZoom >= teleStop * switchStart
        val alignPeriod = if (pair >= mainIndex) ALIGN_EVERY_FRAMES_MAIN else ALIGN_EVERY_FRAMES_UW
        val allowPeriodicAlign = zoomSteady && !settledOnTele && wide.frames % alignPeriod == 0L
        if (live && (!a.aligned || a.needsRefresh || allowPeriodicAlign)) {
            measureAlignment()
        }
        render(fromCamera = true, preview = true)
    }

    private fun isLive(index: Int) = inputs[index].frames > pairMarks[index]

    /**
     * Always render the currently streaming [pair] so zooming 1x -> 0.6x never flips across
     * an unstreamed pair boundary (which previously caused safeScale to jump forward then back).
     */
    private fun renderPairFor(@Suppress("UNUSED_PARAMETER") zoom: Float): Int = pair

    private fun switchStartFor(p: Int): Float =
        if (p >= mainIndex) SWITCH_START_TELE else SWITCH_START_UW

    /** Draws the picture at the display zoom, from the newest frame of each lens. */
    private fun render(fromCamera: Boolean, preview: Boolean) {
        val previewSurface = previewEgl ?: return
        val now = System.nanoTime()
        val outNs = when {
            lastOutNs == 0L -> wide.timestamp
            fromCamera -> maxOf(wide.timestamp, lastOutNs + 1_000_000L)
            else -> lastOutNs + (now - lastOutWallNs)
        }
        val rawZoom = displayZoom ?: wideStop
        var effectiveZoom = rawZoom
        val rPair: Int
        val zoom: Float
        val params: Layers
        val wideTex: Int
        val teleTex: Int
        if (isDual) {
            if (lateWideGlideStartNs != 0L) {
                val t = ((now - lateWideGlideStartNs).toFloat() / LATE_WIDE_GLIDE_NS).coerceIn(0f, 1f)
                if (t >= 1f || rawZoom >= lateWideGlideFrom) {
                    lateWideGlideStartNs = 0L
                } else {
                    val eased = smoothstep(t)
                    effectiveZoom = exp(ln(lateWideGlideFrom) + (ln(rawZoom) - ln(lateWideGlideFrom)) * eased)
                }
            }
            rPair = renderPairFor(effectiveZoom)
            val rWideStop = stops[rPair]
            zoom = effectiveZoom.coerceAtLeast(rWideStop)
            if (rawZoom < rWideStop * 0.999f) {
                heldWideStop = rWideStop
            } else if (lateWideGlideStartNs == 0L) {
                heldWideStop = 0f
            }
            renderedZoom = displayZoom ?: 0f
            params = layers(rPair, zoom, now)
            wideTex = inputs[rPair].upright.texture
            teleTex = inputs[rPair + 1].upright.texture
        } else {
            rPair = 0
            zoom = rawZoom.coerceAtLeast(stops[0])
            renderedZoom = displayZoom ?: 0f
            params = renderLayers.apply {
                wideK = 1f
                wideShiftX = 0f
                wideShiftY = 0f
                wideGainR = 1f
                wideGainG = 1f
                wideGainB = 1f
                teleK = 1f
                teleShiftX = 0f
                teleShiftY = 0f
                teleMix = 0f
            }
            wideTex = inputs[0].upright.texture
            teleTex = wideTex
        }
        // Sample per-scanline rolling-shutter-compensated 200 Hz gyroscope EIS / 360-deg Horizon Lock.
        val activeHasOis = !isDual || zoom >= 0.98f
        val gyro = gyroStabilizer
        if (gyro != null) {
            val frameTs = if (isDual && params.teleMix >= 0.5f) inputs[rPair + 1].timestamp else inputs[rPair].timestamp
            gyro.sampleScanline(frameTs, telemetry?.exposureNs ?: 0L, readoutNs, zoom, activeHasOis, eisSample)
        } else {
            eisSample[0] = 0f; eisSample[1] = 0f; eisSample[2] = 0f; eisSample[3] = 0f
            eisSample[4] = 1f; eisSample[5] = 0f; eisSample[6] = 1f; eisSample[7] = 0f
            eisSample[8] = 1f
        }
        val eisActive = eisSample[8] < 0.999f

        // Smoothly interpolate human/face semantic mask on the GL thread so relighting never pops.
        val faceTargetW = if (targetFaceDetected) 1f else 0f
        smoothFaceWeight += (faceTargetW - smoothFaceWeight) * 0.12f
        if (targetFaceDetected) {
            // Map 1x sensor face UV to current zoom framing if zoomed digitally.
            val k = if (!isDual) (1f / zoom.coerceAtLeast(1f)) else if (params.teleMix >= 0.5f) params.teleK else params.wideK
            val mappedU = (0.5f + (targetFaceU - 0.5f) / k).coerceIn(0f, 1f)
            val mappedV = (0.5f + (targetFaceV - 0.5f) / k).coerceIn(0f, 1f)
            val mappedRu = (targetFaceRu / k).coerceIn(0.08f, 0.55f)
            val mappedRv = (targetFaceRv / k).coerceIn(0.10f, 0.65f)
            smoothFaceU += (mappedU - smoothFaceU) * 0.18f
            smoothFaceV += (mappedV - smoothFaceV) * 0.18f
            smoothFaceRu += (mappedRu - smoothFaceRu) * 0.18f
            smoothFaceRv += (mappedRv - smoothFaceRv) * 0.18f
        }
        telemetry?.let {
            it.zoom = zoom
            it.activeLens = if (!isDual) "${stops[0]}x" else if (params.teleMix >= 0.5f) "${stops[rPair + 1]}x" else "${stops[rPair]}x"
        }

        val usePost = hdrNrEnabled
        val encoder = encoderEgl
        val shouldEncode = encoder != null && (lastEncodedNs == 0L || outNs >= lastEncodedNs + encodeIntervalNs - encodeSlackNs)
        val needBlit = usePost || eisActive || !isDual

        var outputTex = 0
        if (needBlit) {
            egl.makeCurrent(previewSurface)
            val baseTex = if (isDual) {
                // Pass 1: composite wide + tele upright into compTarget.
                compTarget.bind()
                composite(uprightOutputSize, IDENTITY_MAT3, params, wideTex, teleTex)
                GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
                compTarget.texture
            } else {
                // Single-stream (HDR 60p or 1x Horizon Lock): skip compTarget copy completely.
                inputs[0].upright.texture
            }

            // Periodically measure real-time dynamic range (luma, P05, P95, clip %) off the GL thread.
            val lumaModulo = if (targetFps >= 60) LUMA_EVERY_FRAMES_60 else LUMA_EVERY_FRAMES
            if (fromCamera && (lumaFrameCounter++ % lumaModulo == 0L)) {
                analyzeLumaAsync(params, wideTex, teleTex)
            }

            if (usePost) {
                // Pass 2a: variance-clamped temporal + spatial NR (linear-denoised output, no tone curve).
                val prevTarget = tnrTargets[tnrIndex]
                val nextIndex = 1 - tnrIndex
                val nextTarget = tnrTargets[nextIndex]
                val zoomJumped = abs(zoom - lastTnrZoom) > 0.015f
                val hasPrev = tnrHasPrev && !zoomJumped
                nextTarget.bind()
                runHdrTnrPass(baseTex, prevTarget.texture, hasPrev)
                GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
                tnrIndex = nextIndex
                tnrHasPrev = true
                lastTnrZoom = zoom
                outputTex = nextTarget.texture

                // Pass 2b: build wide, halo-free local illumination map (64x112) in 4 tiny separable passes.
                buildIlluminationMap(outputTex)
            } else {
                outputTex = baseTex
            }
        } else if (fromCamera && telemetry != null && (lumaFrameCounter++ % LUMA_EVERY_FRAMES == 0L)) {
            egl.makeCurrent(previewSurface)
            analyzeLumaAsync(params, wideTex, teleTex)
        }

        if (preview) {
            egl.makeCurrent(previewSurface)
            if (needBlit) {
                blitWithOptionalHud(outputTex, previewSize, IDENTITY_MAT3, showHud = false, applyHdr = usePost)
            } else {
                composite(previewSize, IDENTITY_MAT3, params, wideTex, teleTex)
            }
            egl.swap(previewSurface, outNs)
        }
        // A steady targetFps grid for the encoder, whatever drew the picture.
        if (shouldEncode) {
            val enc = encoder!!
            val encodeNs = if (lastEncodedNs == 0L || outNs - lastEncodedNs > 2 * encodeIntervalNs) outNs else lastEncodedNs + encodeIntervalNs
            egl.makeCurrent(enc)
            telemetry?.logFrame()
            if (needBlit) {
                blitWithOptionalHud(outputTex, outputSize, sensorMat3, showHud = false, applyHdr = usePost)
            } else {
                composite(outputSize, sensorMat3, params, wideTex, teleTex)
            }
            egl.swap(enc, encodeNs)
            lastEncodedNs = encodeNs
        }
        lastOutNs = outNs
        lastOutWallNs = now
    }

    private fun runHdrTnrPass(curTex: Int, prevTex: Int, hasPrev: Boolean) {
        GLES30.glViewport(0, 0, uprightOutputSize.width, uprightOutputSize.height)
        GLES30.glUseProgram(hdrTnrProgram)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, curTex)
        GLES30.glUniform1i(hdrUCurLoc, 0)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE1)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, prevTex)
        GLES30.glUniform1i(hdrUPrevLoc, 1)
        GLES30.glUniform1i(hdrUHasPrevLoc, if (hasPrev) 1 else 0)
        GLES30.glUniform1i(hdrUFastModeLoc, if (fastTnrMode) 1 else 0)
        GlQuad.draw(hdrAPosLoc)
    }

    /** Multi-scale wide separable Gaussian blur on 64x112 to produce a smooth local illumination field. */
    private fun buildIlluminationMap(srcTex: Int) {
        GLES30.glViewport(0, 0, ILLUM_W, ILLUM_H)
        GLES30.glUseProgram(illumProgram)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glUniform1i(illumUTexLoc, 0)
        val dx = 1f / ILLUM_W
        val dy = 1f / ILLUM_H
        // Pass 1: downsample + luma + horizontal blur (stride 1.5)
        illumA.bind()
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, srcTex)
        GLES30.glUniform2f(illumUDirLoc, dx * 1.5f, 0f)
        GLES30.glUniform1i(illumULumaPassLoc, 1)
        GlQuad.draw(illumAPosLoc)
        // Pass 2: vertical blur (stride 1.5)
        illumB.bind()
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, illumA.texture)
        GLES30.glUniform2f(illumUDirLoc, 0f, dy * 1.5f)
        GLES30.glUniform1i(illumULumaPassLoc, 0)
        GlQuad.draw(illumAPosLoc)
        // Pass 3: wide horizontal blur (stride 3.0)
        illumA.bind()
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, illumB.texture)
        GLES30.glUniform2f(illumUDirLoc, dx * 3.0f, 0f)
        GlQuad.draw(illumAPosLoc)
        // Pass 4: wide vertical blur (stride 3.0) -> final smooth illumination field in illumB
        illumB.bind()
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, illumA.texture)
        GLES30.glUniform2f(illumUDirLoc, 0f, dy * 3.0f)
        GlQuad.draw(illumAPosLoc)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
    }

    private fun blitWithOptionalHud(
        srcTex: Int,
        size: Size,
        outMatrix: FloatArray,
        showHud: Boolean,
        applyHdr: Boolean,
    ) {
        GLES30.glViewport(0, 0, size.width, size.height)
        GLES30.glUseProgram(blitProgram)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, srcTex)
        GLES30.glUniform1i(blitUTexLoc, 0)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE1)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, hudTexture)
        GLES30.glUniform1i(blitUHudLoc, 1)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE2)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, illumB.texture)
        GLES30.glUniform1i(blitUIllumLoc, 2)
        GLES30.glUniformMatrix3fv(blitUOutLoc, 1, false, outMatrix, 0)
        GLES30.glUniform1i(blitUShowHudLoc, if (showHud) 1 else 0)
        GLES30.glUniform1i(blitUHdrOnLoc, if (applyHdr) 1 else 0)
        GLES30.glUniform1f(blitUEvPullLoc, smoothEvPull)
        GLES30.glUniform1f(blitUShadowLiftLoc, smoothShadowLift)
        GLES30.glUniform1f(blitUHiCompressLoc, smoothHiCompress)
        // Expand elliptical semantic region slightly downward to gently include face + upper person.
        GLES30.glUniform4f(
            blitUFaceRectLoc,
            smoothFaceU,
            (smoothFaceV - smoothFaceRv * 0.25f).coerceIn(0f, 1f),
            smoothFaceRu * 1.6f,
            smoothFaceRv * 2.0f,
        )
        GLES30.glUniform1f(blitUFaceWeightLoc, smoothFaceWeight)
        GLES30.glUniform2f(blitUEisShiftStartLoc, eisSample[0], eisSample[1])
        GLES30.glUniform2f(blitUEisShiftEndLoc, eisSample[2], eisSample[3])
        GLES30.glUniform2f(blitUEisRotStartLoc, eisSample[4], eisSample[5])
        GLES30.glUniform2f(blitUEisRotEndLoc, eisSample[6], eisSample[7])
        GLES30.glUniform1f(blitUEisScaleLoc, eisSample[8])
        GLES30.glUniform1f(blitUEisAspectLoc, uprightAspect)
        GlQuad.draw(blitAPosLoc)
    }

    private fun maybeUploadHud(nowNs: Long) {
        val t = telemetry ?: return
        if (nowNs - lastHudUploadNs < HUD_UPDATE_NS) return
        lastHudUploadNs = nowNs
        t.drawHud(hudBitmap)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, hudTexture)
        GLUtils.texSubImage2D(GLES30.GL_TEXTURE_2D, 0, 0, 0, hudBitmap)
    }

    /** Captures a tiny 96x160 copy of the current view and computes histogram percentiles off the GL thread. */
    private fun analyzeLumaAsync(params: Layers, wideTex: Int, teleTex: Int) {
        if (!lumaInFlight.compareAndSet(false, true)) return
        captureSmall(lumaSmall, params, lumaBytes, wideTex, teleTex)
        alignExecutor.execute {
            try {
                lumaHist.fill(0)
                val total = SMALL_W * SMALL_H
                var sumL = 0L
                var clipped = 0
                var crushed = 0
                var b = 0
                for (i in 0 until total) {
                    val r = lumaBytes[b].toInt() and 0xff
                    val g = lumaBytes[b + 1].toInt() and 0xff
                    val bl = lumaBytes[b + 2].toInt() and 0xff
                    val y = ((54 * r + 183 * g + 19 * bl) shr 8).coerceIn(0, 255)
                    lumaHist[y]++
                    sumL += y
                    if (r >= 246 || g >= 246 || bl >= 246) clipped++
                    if (y <= 14) crushed++
                    b += 4
                }
                val p05Target = (total * 0.05).toInt()
                val p95Target = (total * 0.95).toInt()
                var acc = 0
                var p05 = 0
                var p95 = 255
                var found05 = false
                for (v in 0..255) {
                    acc += lumaHist[v]
                    if (!found05 && acc >= p05Target) {
                        p05 = v
                        found05 = true
                    }
                    if (acc >= p95Target) {
                        p95 = v
                        break
                    }
                }
                val meanNorm = sumL.toFloat() / (total * 255f)
                val p05Norm = p05 / 255f
                val p95Norm = p95 / 255f
                val clipPct = clipped * 100f / total
                val crushPct = crushed * 100f / total

                // Closed-loop ETTR highlight-protection AE controller:
                // - Normal scenes cap at -1.65 EV so 8-bit shadows stay clean.
                // - Extreme sunlit/backlit scenes (clipPct > 5% at low ISO <= 180) unlock up to
                //   -2.35 EV so direct sun, sky clouds, and sunlit road retain detail while the
                //   log-space Local Smart HDR tone mapper lifts shadows back cleanly.
                if (hdrNrEnabled) {
                    val iso = telemetry?.iso ?: 100
                    val isoFactor = ((1400f - iso) / 1150f).coerceIn(0f, 1f)
                    val extremeSunBoost = if (clipPct > 5.0f && iso <= 180) {
                        ((clipPct - 5.0f) / 8.0f).coerceIn(0f, 1f) * 0.70f
                    } else {
                        0f
                    }
                    val baseMaxPull = 0.45f + 1.25f * isoFactor + extremeSunBoost
                    // Keep backlit human subjects slightly brighter when a face is present.
                    val maxPull = if (targetFaceDetected) baseMaxPull * 0.85f else baseMaxPull
                    val shadowHasRoom = p05Norm >= 0.045f || clipPct > 5.0f
                    var nextEv = ettrEvPull
                    when {
                        clipPct > 8.0f && shadowHasRoom -> nextEv -= 0.12f
                        (clipPct > 2.5f || p95Norm > 0.88f) && shadowHasRoom -> nextEv -= 0.07f
                        clipPct < 0.6f && (p95Norm < 0.72f || p05Norm < 0.035f) && meanNorm < 0.48f -> nextEv += 0.045f
                    }
                    nextEv = nextEv.coerceIn(-maxPull, 0f)
                    ettrEvPull = nextEv
                    onHdrEvRequest?.invoke(nextEv)
                    // Tightly track camera AE glide so GPU shadow restoration stays locked to sensor light.
                    smoothEvPull += (-nextEv - smoothEvPull) * 0.16f
                } else {
                    ettrEvPull = 0f
                    smoothEvPull = 0f
                }

                // Scene-adaptive shadow lift & highlight compression with smooth exponential damping.
                val targetLift = ((0.26f - p05Norm) * 2.1f + (0.48f - meanNorm).coerceAtLeast(0f) * 0.55f)
                    .coerceIn(0.24f, 0.72f)
                val targetCompress = ((p95Norm - 0.52f) * 1.45f + (clipPct / 100f) * 1.5f)
                    .coerceIn(0.22f, 0.78f)
                smoothShadowLift += (targetLift - smoothShadowLift) * TONE_SMOOTH_ALPHA
                smoothHiCompress += (targetCompress - smoothHiCompress) * TONE_SMOOTH_ALPHA

                telemetry?.let { t ->
                    t.evPull = ettrEvPull
                    t.lumaMeanPct = meanNorm * 100f
                    t.p05Pct = p05Norm * 100f
                    t.p95Pct = p95Norm * 100f
                    t.clipPct = clipPct
                    t.crushPct = crushPct
                    t.shadowLift = smoothShadowLift
                    t.hiCompress = smoothHiCompress
                }
            } finally {
                lumaInFlight.set(false)
            }
        }
    }

    /**
     * What to draw at [zoom] for pair [rPair], anchored to the 1x main lens center ([mainIndex]):
     *  - Below 1x (UW + Main, rPair < mainIndex): Main stays fixed at (0, 0) while UW is shifted
     *    and subtly edge-cropped so 0.6x shares 1x's center throughout 0.6x..1x.
     *  - Above 1x (Main + Tele, rPair >= mainIndex): Main stays fixed at (0, 0) while Tele is
     *    shifted by (-shiftX, -shiftY) (up to MAX_ANCHOR_SHIFT) and edge-cropped so 5x shares 1x's
     *    center with zero sideways drift on 1x -> 5x.
     */
    private fun layers(rPair: Int, zoom: Float, nowNs: Long): Layers {
        val a = alignments[rPair]
        val rWideStop = stops[rPair]
        val rTeleStop = stops[rPair + 1]
        val switchStart = switchStartFor(rPair)
        val alignFrom = rWideStop * (rTeleStop / rWideStop).pow(ALIGN_FROM_FRACTION)
        val toward = if (a.aligned) smoothstep(((zoom - alignFrom) / (rTeleStop * switchStart - alignFrom)).coerceIn(0f, 1f)) else 0f
        val baseMix = if (hasFreshFrame[rPair + 1]) {
            smoothstep(((zoom - rTeleStop * switchStart) / (rTeleStop * (1f - switchStart))).coerceIn(0f, 1f))
        } else {
            0f
        }
        val teleMix = if (rPair == lateTeleFadePair && baseMix > 0f) {
            val fade = smoothstep(((nowNs - lateTeleFadeStartNs).toFloat() / LATE_TELE_FADE_NS).coerceIn(0f, 1f))
            if (fade >= 1f) lateTeleFadePair = -1
            baseMix * fade
        } else {
            baseMix
        }

        // True calibrated optical scale correction between the pair's wide and tele sensors so
        // magnification matches identically (< 1%) across the entire crossfade with zero double-vision.
        val scaleFix = if (a.aligned) a.scaleFix else 1f
        val ratio = rWideStop / rTeleStop
        var wK = rWideStop / zoom
        var wShiftX = 0f
        var wShiftY = 0f
        var tK = rTeleStop / zoom
        var tShiftX = 0f
        var tShiftY = 0f

        if (a.aligned) {
            if (rPair < mainIndex) {
                // Pair below 1x (UW + Main): keep 1x Main fixed at (0, 0) with zero shift and 1.0
                // scale at 1x, while UW is shifted & scale-matched onto 1x's optical center.
                val effRatio = ratio * scaleFix
                val anchorX = a.shiftX.coerceIn(-MAX_ANCHOR_SHIFT, MAX_ANCHOR_SHIFT)
                val anchorY = a.shiftY.coerceIn(-MAX_ANCHOR_SHIFT, MAX_ANCHOR_SHIFT)
                val remX = a.shiftX - anchorX
                val remY = a.shiftY - anchorY
                wShiftX = (anchorX + remX * toward) * effRatio
                wShiftY = (anchorY + remY * toward) * effRatio
                wK = (rWideStop * scaleFix) / zoom
                // Constant safeScale across the entire 0.6x..1x..3x range of this pair so zooming
                // from 1x down to 0.6x is strictly monotonic (never jumps forward then backward).
                val maxW = maxOf(abs(anchorX * effRatio), abs(anchorY * effRatio))
                val minScaleEdge = if (scaleFix > 1f) 1f / scaleFix else 1f
                val safeScale = minOf(1f / (1f + 2f * maxW), minScaleEdge)
                wK *= safeScale
                tK *= safeScale
            } else {
                // Pair at/above 1x (Main + Tele): keep 1x Main fixed at (0, 0) at 1x, while 5x Tele
                // is shifted (+anchorX, +anchorY) and scale-calibrated (rTeleStop * scaleFix) onto
                // 1x Main's exact optical center so every pixel overlaps with zero ghosting.
                val anchorX = a.shiftX.coerceIn(-MAX_ANCHOR_SHIFT, MAX_ANCHOR_SHIFT)
                val anchorY = a.shiftY.coerceIn(-MAX_ANCHOR_SHIFT, MAX_ANCHOR_SHIFT)
                val remX = a.shiftX - anchorX
                val remY = a.shiftY - anchorY
                tShiftX = anchorX
                tShiftY = anchorY
                tK = (rTeleStop * scaleFix) / zoom
                // Edge-safe scale ramps smoothly with `toward` (1.0 at 1x, constant from switchStart..5x),
                // applied identically to BOTH wK and tK so magnification stays locked 1:1.
                val maxT = maxOf(abs(anchorX), abs(anchorY))
                val teleEdge = maxOf(1f, scaleFix) * (1f + 2f * maxT)
                if (teleEdge > 1f) {
                    val anchorScale = 1f / (1f + (teleEdge - 1f) * toward)
                    wK *= anchorScale
                    tK *= anchorScale
                }
                // Only extreme close-up parallax beyond MAX_ANCHOR_SHIFT blends subtly into Main.
                wShiftX = remX * toward * ratio
                wShiftY = remY * toward * ratio
            }
        }

        // Two-way exposure & white-balance matching across the blend window:
        // Wide smoothly warms/tints halfway toward Tele before the crossfade, while Tele starts
        // matched to Wide's tone and glides smoothly to its own true tone by teleMix = 1.0,
        // eliminating any brightness/color step ("jedug") at the switch point.
        val gR = a.gain[0]
        val gG = a.gain[1]
        val gB = a.gain[2]
        val wideTint = toward * (0.55f + 0.45f * teleMix)
        val teleTint = (1f - teleMix) * 0.45f
        val invR = (1f / gR).coerceIn(MIN_GAIN, MAX_GAIN)
        val invG = (1f / gG).coerceIn(MIN_GAIN, MAX_GAIN)
        val invB = (1f / gB).coerceIn(MIN_GAIN, MAX_GAIN)

        return renderLayers.apply {
            wideK = wK
            wideShiftX = wShiftX
            wideShiftY = wShiftY
            wideGainR = 1f + (gR - 1f) * wideTint
            wideGainG = 1f + (gG - 1f) * wideTint
            wideGainB = 1f + (gB - 1f) * wideTint
            teleK = tK
            teleShiftX = tShiftX
            teleShiftY = tShiftY
            teleGainR = 1f + (invR - 1f) * teleTint
            teleGainG = 1f + (invG - 1f) * teleTint
            teleGainB = 1f + (invB - 1f) * teleTint
            this.teleMix = teleMix
        }
    }

    private class Layers(
        var wideK: Float = 1f,
        var wideShiftX: Float = 0f,
        var wideShiftY: Float = 0f,
        var wideGainR: Float = 1f,
        var wideGainG: Float = 1f,
        var wideGainB: Float = 1f,
        var teleK: Float = 1f,
        var teleShiftX: Float = 0f,
        var teleShiftY: Float = 0f,
        var teleGainR: Float = 1f,
        var teleGainG: Float = 1f,
        var teleGainB: Float = 1f,
        var teleMix: Float = 0f,
    )

    private fun composite(
        size: Size,
        outMatrix: FloatArray,
        layers: Layers,
        wideTex: Int,
        teleTex: Int,
    ) {
        GLES30.glViewport(0, 0, size.width, size.height)
        GLES30.glUseProgram(compositeProgram)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, wideTex)
        GLES30.glUniform1i(uWideLoc, 0)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE1)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, teleTex)
        GLES30.glUniform1i(uTeleLoc, 1)
        GLES30.glUniform1f(uWideKLoc, layers.wideK)
        GLES30.glUniform2f(uWideShiftLoc, layers.wideShiftX, layers.wideShiftY)
        GLES30.glUniform3f(uWideGainLoc, layers.wideGainR, layers.wideGainG, layers.wideGainB)
        GLES30.glUniform1f(uTeleKLoc, layers.teleK)
        GLES30.glUniform2f(uTeleShiftLoc, layers.teleShiftX, layers.teleShiftY)
        GLES30.glUniform3f(uTeleGainLoc, layers.teleGainR, layers.teleGainG, layers.teleGainB)
        GLES30.glUniform1f(uTeleMixLoc, layers.teleMix)
        GLES30.glUniformMatrix3fv(uOutLoc, 1, false, outMatrix, 0)
        GlQuad.draw(aPosLoc)
    }

    /**
     * Captures two tiny GPU copies on the GL thread and offloads luma extraction + OpenCV
     * scale-calibrated phase correlation to [alignExecutor] so the GL render thread never stalls.
     */
    private fun measureAlignment() {
        val ref = refMat ?: return
        val teleCopy = teleMat ?: return
        if (!alignInFlight.compareAndSet(false, true)) return
        val alignPair = pair
        val aSnap = alignments[alignPair]
        val needScaleCal = !aSnap.scaleCalibrated
        val curScaleFix = aSnap.scaleFix
        val wideTex = wide.upright.texture
        val teleTex = tele.upright.texture
        // Capture wide cropped to the nominal (or calibrated) tele view, and tele at full 1:1 view.
        alignLayers.apply {
            wideK = if (alignPair < mainIndex) (wideStop * curScaleFix) / teleStop else wideStop / (teleStop * curScaleFix)
            wideShiftX = 0f
            wideShiftY = 0f
            wideGainR = 1f
            wideGainG = 1f
            wideGainB = 1f
            teleK = 1f
            teleShiftX = 0f
            teleShiftY = 0f
            teleGainR = 1f
            teleGainG = 1f
            teleGainB = 1f
            teleMix = 0f
        }
        captureSmall(refSmall, alignLayers, refBytes, wideTex, teleTex)
        alignLayers.apply {
            wideK = 1f
            teleK = 1f
            teleShiftX = 0f
            teleShiftY = 0f
            teleMix = 1f
        }
        captureSmall(teleSmall, alignLayers, teleBytes, wideTex, teleTex)
        alignExecutor.execute {
            try {
                extractLumaAndMeans(refBytes, ref, wideMeans)
                extractLumaAndMeans(teleBytes, teleCopy, means)
                var bestShift = Imgproc.phaseCorrelate(ref, teleCopy, window, phaseResponse)
                var bestResp = phaseResponse[0]
                var bestScale = curScaleFix

                // One-time optical scale calibration per pair: sweeps scale candidates around 1.0
                // and picks the magnification whose phaseCorrelate peak is sharpest, fixing any
                // slight focal-length / 16:9 crop mismatch between physical sensors.
                val scaled = scaledMat
                if (needScaleCal && scaled != null) {
                    var bestRelScale = 1.0f
                    val coarse = floatArrayOf(0.90f, 0.94f, 0.97f, 1.00f, 1.03f, 1.06f, 1.10f)
                    for (s in coarse) {
                        val candidate = if (s == 1.0f) teleCopy else scaleCentered(teleCopy, scaled, s)
                        val sh = Imgproc.phaseCorrelate(ref, candidate, window, phaseResponse)
                        if (phaseResponse[0] > bestResp) {
                            bestResp = phaseResponse[0]
                            bestShift = sh
                            bestRelScale = s
                        }
                    }
                    // Fine step around best coarse scale (+/- 0.015).
                    for (delta in floatArrayOf(-0.015f, 0.015f)) {
                        val s = (bestRelScale + delta).coerceIn(0.88f, 1.12f)
                        val candidate = scaleCentered(teleCopy, scaled, s)
                        val sh = Imgproc.phaseCorrelate(ref, candidate, window, phaseResponse)
                        if (phaseResponse[0] > bestResp) {
                            bestResp = phaseResponse[0]
                            bestShift = sh
                            bestRelScale = s
                        }
                    }
                    // scaleCentered(tele, s) zooms tele in by s; matching that in layers() multiplies
                    // tele's effective stop by 1/s (for pair 1) or wide's stop by s (for pair 0).
                    bestScale = if (alignPair < mainIndex) {
                        (curScaleFix * bestRelScale).coerceIn(0.88f, 1.12f)
                    } else {
                        (curScaleFix / bestRelScale).coerceIn(0.88f, 1.12f)
                    }
                }

                val dx = (bestShift.x / SMALL_W).toFloat()
                val dy = (bestShift.y / SMALL_H).toFloat()
                if (bestResp >= MIN_RESPONSE && abs(dx) <= MAX_SHIFT && abs(dy) <= MAX_SHIFT) {
                    val g0 = if (wideMeans[0] > 4f) (means[0] / wideMeans[0]).coerceIn(MIN_GAIN, MAX_GAIN) else 1f
                    val g1 = if (wideMeans[1] > 4f) (means[1] / wideMeans[1]).coerceIn(MIN_GAIN, MAX_GAIN) else 1f
                    val g2 = if (wideMeans[2] > 4f) (means[2] / wideMeans[2]).coerceIn(MIN_GAIN, MAX_GAIN) else 1f
                    handler.post {
                        val a = alignments[alignPair]
                        val first = !a.aligned
                        val refreshing = a.needsRefresh
                        // For UW (pair 0) where shift is visible at 0.6x, filter noisy updates;
                        // for Main+Tele (pair 1) updates happen while on 1x (invisible), so keep them fresh.
                        if (!first && !refreshing && alignPair < mainIndex && bestResp < MIN_RESPONSE_SETTLED) return@post
                        if (needScaleCal && bestResp >= MIN_RESPONSE_SCALE) {
                            a.scaleFix = bestScale
                            a.scaleCalibrated = true
                            Log.d(TAG, "Pair $alignPair calibrated optical scaleFix=$bestScale (resp=$bestResp)")
                        }
                        val k = when {
                            first -> 1f
                            refreshing -> 0.75f
                            alignPair < mainIndex -> SETTLED_UW_SMOOTHING
                            else -> SMOOTHING
                        }
                        if (first || refreshing || alignPair >= mainIndex || abs(dx - a.shiftX) > ALIGN_DEADBAND) {
                            a.shiftX += (dx - a.shiftX) * k
                        }
                        if (first || refreshing || alignPair >= mainIndex || abs(dy - a.shiftY) > ALIGN_DEADBAND) {
                            a.shiftY += (dy - a.shiftY) * k
                        }
                        a.gain[0] += (g0 - a.gain[0]) * k
                        a.gain[1] += (g1 - a.gain[1]) * k
                        a.gain[2] += (g2 - a.gain[2]) * k
                        a.aligned = true
                        a.needsRefresh = false
                        if (first) Log.d(TAG, "Pair $alignPair aligned: shift ($dx, $dy), scale=${a.scaleFix}, gains ${a.gain.joinToString()}, response $bestResp")
                    }
                }
            } finally {
                alignInFlight.set(false)
            }
        }
    }

    /** Scales [src] about its image center by [scale] into [dst] without allocating native Mats. */
    private fun scaleCentered(src: Mat, dst: Mat, scale: Float): Mat {
        val cx = SMALL_W * 0.5
        val cy = SMALL_H * 0.5
        val m = Mat(2, 3, CvType.CV_64F)
        try {
            m.put(
                0,
                0,
                scale.toDouble(),
                0.0,
                cx * (1.0 - scale),
                0.0,
                scale.toDouble(),
                cy * (1.0 - scale),
            )
            Imgproc.warpAffine(src, dst, m, src.size(), Imgproc.INTER_LINEAR, org.opencv.core.Core.BORDER_REPLICATE)
        } finally {
            m.release()
        }
        return dst
    }

    private fun captureSmall(target: GlTarget, layers: Layers, dst: ByteArray, wideTex: Int, teleTex: Int) {
        target.bind()
        composite(SMALL, IDENTITY_MAT3, layers, wideTex, teleTex)
        readback.clear()
        GLES30.glReadPixels(0, 0, SMALL_W, SMALL_H, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, readback)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        readback.get(dst)
    }

    private fun extractLumaAndMeans(src: ByteArray, into: Mat, outMeans: FloatArray) {
        var sumR = 0f
        var sumG = 0f
        var sumB = 0f
        var count = 0
        val x0 = SMALL_W / 5
        val x1 = SMALL_W * 4 / 5
        val y0 = SMALL_H / 5
        val y1 = SMALL_H * 4 / 5
        var idx = 0
        var bIdx = 0
        for (y in 0 until SMALL_H) {
            val inY = y in y0 until y1
            for (x in 0 until SMALL_W) {
                val r = src[bIdx].toInt() and 0xff
                val g = src[bIdx + 1].toInt() and 0xff
                val b = src[bIdx + 2].toInt() and 0xff
                luma[idx++] = 0.299f * r + 0.587f * g + 0.114f * b
                if (inY && x in x0 until x1) {
                    sumR += r
                    sumG += g
                    sumB += b
                    count++
                }
                bIdx += 4
            }
        }
        outMeans[0] = sumR / count
        outMeans[1] = sumG / count
        outMeans[2] = sumB / count
        into.put(0, 0, luma)
    }

    private fun smoothstep(x: Float) = x * x * (3 - 2 * x)

    private fun <T> onGl(block: () -> T): T {
        if (Thread.currentThread() === thread) return block()
        val task = FutureTask(block)
        handler.post(task)
        return task.get()
    }

    private companion object {
        const val TAG = "zeMaster"
        const val LATE_TELE_FADE_NS = 240_000_000L
        const val LATE_WIDE_GLIDE_NS = 220_000_000L
        // Alignment: how often (wide frames), on what, how much each new measurement counts, and
        // when one is trusted. 96x160 is 3.75x lighter than 180x320 while phaseCorrelate stays sub-pixel.
        const val ALIGN_EVERY_FRAMES_MAIN = 8L
        const val ALIGN_EVERY_FRAMES_UW = 18L
        const val LUMA_EVERY_FRAMES = 3L
        const val LUMA_EVERY_FRAMES_60 = 6L
        const val TONE_SMOOTH_ALPHA = 0.055f
        const val HUD_UPDATE_NS = 180_000_000L
        const val SMALL_W = 96
        const val SMALL_H = 160
        val SMALL = Size(SMALL_W, SMALL_H)
        const val ILLUM_W = 64
        const val ILLUM_H = 112
        val ILLUM_SIZE = Size(ILLUM_W, ILLUM_H)
        const val SMOOTHING = 0.32f
        const val SETTLED_UW_SMOOTHING = 0.08f
        const val ALIGN_DEADBAND = 0.010f
        const val MIN_RESPONSE = 0.10
        const val MIN_RESPONSE_SETTLED = 0.18
        const val MIN_RESPONSE_SCALE = 0.16
        const val MAX_SHIFT = 0.25f
        // Max shift applied directly to UW / Tele to lock their optical center onto 1x without over-cropping.
        const val MAX_ANCHOR_SHIFT = 0.15f
        const val MIN_GAIN = 0.6f
        const val MAX_GAIN = 1.6f
        // Wide feathered crossfade windows so the narrower lens melts organically into the center
        // while zooming instead of popping sharply ("jedug") at the stop.
        const val ALIGN_FROM_FRACTION = 0.12f
        const val SWITCH_START_UW = 0.78f
        const val SWITCH_START_TELE = 0.72f

        // Wide lens sampled at its scale (k = its zoom / picture zoom), moved and tinted; the tele
        // melts seamlessly over it across a wide feathered radial/edge window with two-way color match.
        // Uses highp float so 1440x2560 UV math has full 24-bit sub-pixel precision (zero FP16 jagged edges).
        const val COMPOSITE_FRAGMENT = """#version 300 es
precision highp float;
in vec2 vTc;
uniform sampler2D uWide;
uniform sampler2D uTele;
uniform float uWideK;
uniform vec2 uWideShift;
uniform vec3 uWideGain;
uniform float uTeleK;
uniform vec2 uTeleShift;
uniform vec3 uTeleGain;
uniform float uTeleMix;
uniform mat3 uOut;
out vec4 color;
void main() {
    vec2 uv = (uOut * vec3(vTc, 1.0)).xy;
    vec3 c = texture(uWide, clamp(0.5 + (uv - 0.5) * uWideK - uWideShift, 0.0, 1.0)).rgb * uWideGain;
    if (uTeleMix > 0.0) {
        vec2 teleUv = 0.5 + (uv - 0.5) * uTeleK + uTeleShift;
        vec2 d = min(teleUv, 1.0 - teleUv);
        // Wide soft edge feather early in the transition (0.18 -> 0.004) so the sharper tele
        // core melts invisibly into the wide surround with zero hard seam or pop.
        float feather = mix(0.18, 0.004, uTeleMix);
        float cover = (uTeleMix >= 0.999 && uTeleK <= 1.001) ? 1.0 : smoothstep(0.0, feather, min(d.x, d.y));
        vec3 tc = texture(uTele, clamp(teleUv, 0.0, 1.0)).rgb * uTeleGain;
        c = mix(c, tc, uTeleMix * cover);
    }
    color = vec4(min(c, vec3(1.0)), 1.0);
}"""

        // Pass 2: Luma/Chroma-aware Bilateral + Variance-Clamped Multi-Frame Temporal NR.
        // Uses full 3x3 neighborhood at 30fps, and ultra-fast 5-tap cross at 60fps so frame pacing
        // stays locked at 60.0 fps with clean, speckle-free shadows and zero motion ghosting.
        const val HDR_TNR_FRAGMENT = """#version 300 es
precision highp float;
in vec2 vTc;
uniform sampler2D uCur;
uniform sampler2D uPrev;
uniform int uHasPrev;
uniform int uFastMode;
out vec4 color;

const vec3 LUMA_W = vec3(0.2126, 0.7152, 0.0722);

void main() {
    vec2 px = 1.0 / vec2(textureSize(uCur, 0));
    vec3 c0 = texture(uCur, vTc).rgb;
    float y0 = dot(c0, LUMA_W);
    float darkMask = 1.0 - smoothstep(0.08, 0.52, y0);
    float lumaSigma = mix(140.0, 52.0, darkMask);
    float chromaSigma = mix(50.0, 14.0, darkMask);

    vec3 lo = c0;
    vec3 hi = c0;
    float sumY = y0 * 1.5;
    float wSumY = 1.5;
    vec3 sumC = (c0 - vec3(y0)) * 1.2;
    float wSumC = 1.2;

    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            if (dx == 0 && dy == 0) continue;
            if (uFastMode != 0 && dx != 0 && dy != 0) continue;
            vec3 s = texture(uCur, clamp(vTc + vec2(float(dx) * px.x, float(dy) * px.y), 0.0, 1.0)).rgb;
            lo = min(lo, s);
            hi = max(hi, s);
            float ys = dot(s, LUMA_W);
            float dyDiff = ys - y0;
            vec3 dc = (s - vec3(ys)) - (c0 - vec3(y0));
            float wy = exp(-dyDiff * dyDiff * lumaSigma);
            float wc = exp(-(dyDiff * dyDiff * chromaSigma + dot(dc, dc) * chromaSigma));
            sumY += ys * wy;
            wSumY += wy;
            sumC += (s - vec3(ys)) * wc;
            wSumC += wc;
        }
    }
    vec3 clean = clamp(vec3(sumY / wSumY) + (sumC / wSumC), 0.0, 1.0);

    if (uHasPrev != 0) {
        vec3 prev = texture(uPrev, vTc).rgb;
        vec3 prevClamped = clamp(prev, lo, hi);
        vec3 diff = clean - prevClamped;
        float maxBlend = mix(0.26, 0.58, darkMask);
        float tWeight = exp(-dot(diff, diff) * 72.0) * maxBlend;
        clean = mix(clean, prevClamped, tWeight);
    }
    color = vec4(clean, 1.0);
}"""

        // Pass 2b: 9-tap separable wide Gaussian blur for halo-free local illumination map.
        const val ILLUM_BLUR_FRAGMENT = """#version 300 es
precision highp float;
in vec2 vTc;
uniform sampler2D uTex;
uniform vec2 uDir;
uniform int uLumaPass;
out vec4 color;

float sampleVal(vec2 uv) {
    vec3 s = texture(uTex, clamp(uv, 0.0, 1.0)).rgb;
    return (uLumaPass != 0) ? dot(s, vec3(0.2126, 0.7152, 0.0722)) : s.r;
}

void main() {
    float sum = sampleVal(vTc) * 0.227027;
    sum += (sampleVal(vTc + uDir * 1.0) + sampleVal(vTc - uDir * 1.0)) * 0.1945946;
    sum += (sampleVal(vTc + uDir * 2.0) + sampleVal(vTc - uDir * 2.0)) * 0.1216216;
    sum += (sampleVal(vTc + uDir * 3.0) + sampleVal(vTc - uDir * 3.0)) * 0.054054;
    sum += (sampleVal(vTc + uDir * 4.0) + sampleVal(vTc - uDir * 4.0)) * 0.016216;
    color = vec4(sum, sum, sum, 1.0);
}"""

        // Pass 3: Gyroscope GPU EIS + Log-Space Local Smart HDR tone mapper (coupled to hardware
        // ETTR uEvPull) + upright telemetry HUD burn-in across the top strip (uv.y in 0.92..0.968).
        const val BLIT_HUD_FRAGMENT = """#version 300 es
precision highp float;
in vec2 vTc;
uniform sampler2D uTex;
uniform sampler2D uIllum;
uniform sampler2D uHud;
uniform mat3 uOut;
uniform int uShowHud;
uniform int uHdrOn;
uniform float uEvPull;
uniform float uShadowLift;
uniform float uHiCompress;
uniform vec4 uFaceRect;
uniform float uFaceWeight;
uniform vec2 uEisShiftStart;
uniform vec2 uEisShiftEnd;
uniform vec2 uEisRotStart;
uniform vec2 uEisRotEnd;
uniform float uEisScale;
uniform float uEisAspect;
out vec4 color;

vec3 localSmartHdr(vec3 c, float envLuma, vec2 suv) {
    // Work in linear light (~gamma 2.0) so lifting shadows preserves true hue & white balance.
    vec3 lin = c * c;
    float pixY = dot(lin, vec3(0.2126, 0.7152, 0.0722));
    float pixSrgb = sqrt(max(pixY, 0.0));
    // Guide combines wide local illumination (74%) + pixel luminance (26%) for halo-free decoupling.
    float guide = mix(envLuma, pixSrgb, 0.26);

    // Semantic human/face mask (from MediaTek hardware FD): gently lifts backlit faces/people
    // while keeping natural warm skin tones like iPhone Smart HDR.
    float personMask = 0.0;
    if (uFaceWeight > 0.005) {
        vec2 rel = (suv - uFaceRect.xy) / max(uFaceRect.zw, vec2(0.05));
        float dist = length(rel);
        personMask = uFaceWeight * smoothstep(1.35, 0.35, dist);
    }

    // Interpolate gain in LOG (EV stops) space rather than linear space!
    // Mixing in linear space caused bright sky/road (guide ~0.55) to inherit a large fraction of
    // shadowGain and re-clip. In EV-stop space, shadows lift cleanly, midtones restore accurately,
    // and bright sky/sunlight actively compresses to preserve cloud & sun detail.
    float faceFill = personMask * (1.0 - smoothstep(0.35, 0.72, pixSrgb)) * 0.48;
    float shadowStops = uEvPull * 1.12 + uShadowLift + faceFill;
    float midStops = uEvPull * 0.50 + uShadowLift * 0.14;
    float hiStops = -uHiCompress * 0.62;
    float wMid = smoothstep(0.05, 0.40, guide);
    float wHi = smoothstep(0.42, 0.80, guide);
    float stops = mix(mix(shadowStops, midStops, wMid), hiStops, wHi);

    // Very gentle micro-contrast detail preservation (keeps texture natural without creating harsh
    // aliased edges on top of ISP sharpening).
    float detailRatio = pixSrgb / max(envLuma, 0.06);
    float localDetail = clamp(pow(max(detailRatio, 0.20), 0.05), 0.95, 1.05);
    float blackProtect = smoothstep(0.002, 0.016, pixSrgb);
    float gain = exp2(stops * blackProtect) * mix(1.0, localDetail, blackProtect);
    vec3 hdr = lin * gain;

    // Chromaticity-preserving filmic highlight shoulder so direct sun & bright clouds roll off
    // smoothly without turning blue sky cyan or harsh clipping.
    float hdrY = dot(hdr, vec3(0.2126, 0.7152, 0.0722));
    float kneeY = hdrY / (1.0 + uHiCompress * 1.15 * max(hdrY - 0.46, 0.0));
    float kneeScale = (hdrY > 0.0005) ? (kneeY / hdrY) : 1.0;
    vec3 mapped = sqrt(clamp(hdr * kneeScale, 0.0, 1.0));

    // Gentle shadow toe lift so deep shaded foliage under harsh sunlight stays detailed and open.
    float mLuma = dot(mapped, vec3(0.2126, 0.7152, 0.0722));
    float toeGamma = mix(0.82, 1.0, smoothstep(0.02, 0.46, mLuma));
    toeGamma = mix(toeGamma, min(toeGamma, 0.88), personMask * 0.5);
    mapped = pow(max(mapped, vec3(0.0001)), vec3(toeGamma));

    // Natural iPhone-like colour: calm shadow saturation, true midtones, clean highlight roll-off.
    float l2 = dot(mapped, vec3(0.2126, 0.7152, 0.0722));
    float shadowSat = mix(0.92, 0.98, smoothstep(0.10, 0.42, l2));
    float faceSat = mix(shadowSat, 0.94, personMask * 0.6);
    float sat = mix(faceSat, 0.86, smoothstep(0.80, 0.99, l2));
    return clamp(mix(vec3(l2), mapped, sat), 0.0, 1.0);
}

void main() {
    vec2 uv = (uOut * vec3(vTc, 1.0)).xy;
    vec2 suv = uv;
    if (uEisScale < 0.999) {
        // Sensor (90 deg rotated) reads out rows right -> left in portrait (scanT = 1.0 - uv.x);
        // interpolating shift & roll across scanT de-warps rolling shutter skew in real time.
        float scanT = 1.0 - uv.x;
        vec2 shift = mix(uEisShiftStart, uEisShiftEnd, scanT);
        vec2 rot = normalize(mix(uEisRotStart, uEisRotEnd, scanT));
        vec2 p = (uv - 0.5) * uEisScale;
        p.x *= uEisAspect;
        p = vec2(p.x * rot.x + p.y * rot.y, -p.x * rot.y + p.y * rot.x);
        p.x /= uEisAspect;
        suv = 0.5 + p + shift;
    }
    suv = clamp(suv, 0.0, 1.0);
    vec3 c = texture(uTex, suv).rgb;
    if (uHdrOn != 0) {
        float env = texture(uIllum, suv).r;
        c = localSmartHdr(c, env, suv);
    }
    if (uShowHud != 0 && uv.x >= 0.02 && uv.x <= 0.98 && uv.y >= 0.92 && uv.y <= 0.968) {
        vec2 hudUv = vec2((uv.x - 0.02) / 0.96, (0.968 - uv.y) / 0.048);
        vec4 h = texture(uHud, hudUv);
        c = mix(c, h.rgb, h.a);
    }
    color = vec4(c, 1.0);
}"""
    }
}
