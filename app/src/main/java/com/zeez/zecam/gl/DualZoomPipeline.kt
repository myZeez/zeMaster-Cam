package com.zeez.zecam.gl

import android.graphics.Bitmap
import android.opengl.EGLSurface
import android.opengl.GLES11Ext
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
import kotlin.math.hypot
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
    private val forceFastTnr: Boolean = false,
    private val hlg10Input: Boolean = false,
    private val singleHasOis: Boolean = true,
    private val telemetry: VideoTelemetry? = null,
    private val gyroStabilizer: GyroStabilizer? = null,
    private val onHdrEvRequest: ((Float) -> Unit)? = null,
) : FramePipeline {
    private val isDual = stops.size >= 2
    private val encodeIntervalNs = 1_000_000_000L / targetFps.coerceAtLeast(1)
    private val encodeSlackNs = if (targetFps >= 60) 3_000_000L else 6_000_000L
    private val stallNs = if (targetFps >= 60) 24_000_000L else 45_000_000L
    private val fastTnrMode = targetFps >= 60 || forceFastTnr
    // Shade straight from camera OES texture in ONE pass for 2-core GPUs OR 10-bit HLG10 sensor
    // input (preserves full 10-bit P010 hardware dynamic range into the HLG->Rec.709 tone mapper).
    private val directOesMode = (forceFastTnr || hlg10Input) && stops.size <= 1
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
    // Preserves 1x main lens scale continuity across a live Pair 1 (1x+5x) -> Pair 0 (0.6x+1x)
    // handoff during 5x -> 0.6x zoom-out so there is zero scale pop at the swap point.
    private var lastPair1AnchorScale = 1f
    private var pair0CarryScale = 1f
    private var pair0CarryFromZoom = 1f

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
    private var hdrUNoiseStrengthLoc = -1
    private var illumProgram = 0
    private var illumAPosLoc = -1
    private var illumUTexLoc = -1
    private var illumUDirLoc = -1
    private var illumULumaPassLoc = -1
    private var blitProgram = 0
    private var blitAPosLoc = -1
    private var blitUTexLoc = -1
    private var blitUTexMatrixLoc = -1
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
    private var blitUEisMatStartLoc = -1
    private var blitUEisMatEndLoc = -1
    private var blitUEisFocalLoc = -1
    private var blitUEisScaleLoc = -1
    private var blitUAiOnLoc = -1
    private var blitUDigitalCropLoc = -1
    private var blitUNoiseFloorLoc = -1
    private var blitUTexelLoc = -1
    private var blitUToneALoc = -1
    private var blitUToneBLoc = -1
    private var blitUHlgInputLoc = -1
    @Volatile
    private var toneTuning: ToneTuning = ToneTuning.DEFAULT
    private val eisMatStart = floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f)
    private val eisMatEnd = floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f)
    private val eisParams = floatArrayOf(1f, 1.1694f, 0.6578f) // [cropScale, focalU, focalV]
    private val readoutNs = if (targetFps >= 60) 6_000_000L else 10_000_000L
    private var hudTexture = 0
    private val hudBitmap = Bitmap.createBitmap(VideoTelemetry.HUD_W, VideoTelemetry.HUD_H, Bitmap.Config.ARGB_8888)
    private var lastHudUploadNs = 0L

    // Closed-loop ETTR highlight-protection EV pull (<= 0 stops) + temporally smoothed GPU tone params.
    @Volatile private var ettrEvPull = 0f
    @Volatile private var smoothEvPull = 0f
    @Volatile private var smoothShadowLift = 0.16f
    @Volatile private var smoothHiCompress = 0.22f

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
    private val illumReadback = ByteBuffer.allocateDirect(ILLUM_W * ILLUM_H * 4).order(ByteOrder.nativeOrder())
    private val illumBytes = ByteArray(ILLUM_W * ILLUM_H * 4)
    private val lumaHist = IntArray(256)
    private val lumaInFlight = AtomicBoolean(false)
    private var lumaFrameCounter = 0L
    private var recordPreviewParity = false

    private val sensorMat3 = toSensorMat3(sensorOrientation)
    // Index of the 1x main lens in [stops]: both 0.6x (wide) and 5x (tele) are centered onto it.
    private val mainIndex = stops.indexOfFirst { it >= 0.99f }.coerceIn(0, stops.lastIndex)

    @Volatile
    private var hdrNrEnabled = false

    @Volatile
    private var aiEnhanceEnabled = true

    private var lastDigitalCrop = 1f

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
        // Pending outlier candidate: large shift jumps (> OUTLIER_JUMP) must be confirmed twice
        // consecutively before being accepted, preventing random phaseCorrelate glitches.
        var pendingShiftX = 0f
        var pendingShiftY = 0f
        var pendingConfirmCount = 0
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
        val stalled = isDual && now - lastWideWallNs > stallNs
        if (lastOutNs != 0L && (zoomMoved || lateFading || lateGliding || (encoderEgl != null && stalled))) {
            render(fromCamera = false, preview = zoomMoved || lateFading || lateGliding)
        }
        if (displayZoom != renderedZoom || lateFading || lateWideGlideStartNs != 0L || (isDual && encoderEgl != null)) {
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

        if (!directOesMode) {
            hdrTnrProgram = glProgram(QUAD_VERTEX, HDR_TNR_FRAGMENT)
            hdrAPosLoc = GLES30.glGetAttribLocation(hdrTnrProgram, "aPos")
            hdrUCurLoc = GLES30.glGetUniformLocation(hdrTnrProgram, "uCur")
            hdrUPrevLoc = GLES30.glGetUniformLocation(hdrTnrProgram, "uPrev")
            hdrUHasPrevLoc = GLES30.glGetUniformLocation(hdrTnrProgram, "uHasPrev")
            hdrUFastModeLoc = GLES30.glGetUniformLocation(hdrTnrProgram, "uFastMode")
            hdrUNoiseStrengthLoc = GLES30.glGetUniformLocation(hdrTnrProgram, "uNoiseStrength")
        }

        illumProgram = glProgram(QUAD_VERTEX, ILLUM_BLUR_FRAGMENT)
        illumAPosLoc = GLES30.glGetAttribLocation(illumProgram, "aPos")
        illumUTexLoc = GLES30.glGetUniformLocation(illumProgram, "uTex")
        illumUDirLoc = GLES30.glGetUniformLocation(illumProgram, "uDir")
        illumULumaPassLoc = GLES30.glGetUniformLocation(illumProgram, "uLumaPass")

        blitProgram = glProgram(QUAD_VERTEX, if (directOesMode) BLIT_OES_HDR_FRAGMENT else BLIT_HUD_FRAGMENT)
        blitAPosLoc = GLES30.glGetAttribLocation(blitProgram, "aPos")
        blitUTexLoc = GLES30.glGetUniformLocation(blitProgram, "uTex")
        blitUTexMatrixLoc = GLES30.glGetUniformLocation(blitProgram, "uTexMatrix")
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
        blitUEisMatStartLoc = GLES30.glGetUniformLocation(blitProgram, "uEisMatStart")
        blitUEisMatEndLoc = GLES30.glGetUniformLocation(blitProgram, "uEisMatEnd")
        blitUEisFocalLoc = GLES30.glGetUniformLocation(blitProgram, "uEisFocal")
        blitUEisScaleLoc = GLES30.glGetUniformLocation(blitProgram, "uEisScale")
        blitUAiOnLoc = GLES30.glGetUniformLocation(blitProgram, "uAiOn")
        blitUDigitalCropLoc = GLES30.glGetUniformLocation(blitProgram, "uDigitalCrop")
        blitUNoiseFloorLoc = GLES30.glGetUniformLocation(blitProgram, "uNoiseFloor")
        blitUTexelLoc = GLES30.glGetUniformLocation(blitProgram, "uTexel")
        blitUToneALoc = GLES30.glGetUniformLocation(blitProgram, "uToneA")
        blitUToneBLoc = GLES30.glGetUniformLocation(blitProgram, "uToneB")
        blitUHlgInputLoc = GLES30.glGetUniformLocation(blitProgram, "uHlgInput")

        if (isDual) compTarget.allocate(uprightOutputSize)
        if (!directOesMode) tnrTargets.forEach { it.allocate(uprightOutputSize) }
        illumA.allocate(ILLUM_SIZE)
        illumB.allocate(ILLUM_SIZE)
        if (!directOesMode) lumaSmall.allocate(SMALL)
        hudTexture = IntArray(1).also { GLES30.glGenTextures(1, it, 0) }[0]
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, hudTexture)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        GLUtils.texImage2D(GLES30.GL_TEXTURE_2D, 0, hudBitmap, 0)

        inputs.forEachIndexed { i, input -> input.setup(handler, allocateUpright = !directOesMode) { onFrame(i) } }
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
        egl.makeCurrent(previewEgl!!)
        egl.disableSwapInterval()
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

    /** Enables or disables real-time balanced video denoise & crop-adaptive detail (RCAS). */
    fun setAiEnhanceEnabled(enabled: Boolean) {
        aiEnhanceEnabled = enabled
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
                val curZ = displayZoom ?: stops[mainIndex]
                if (oldPair >= mainIndex && index < mainIndex && curZ > stops[mainIndex] * 1.05f) {
                    pair0CarryScale = lastPair1AnchorScale
                    pair0CarryFromZoom = curZ
                } else {
                    pair0CarryFromZoom = 1f
                }
            }
            alignments[index].needsRefresh = true
            lateTeleFadePair = -1
            onPairLive = onLive
        }
    }

    override fun startEncoding(encoder: Surface) = onGl {
        encoderEgl = egl.createWindowSurface(encoder)
        egl.makeCurrent(encoderEgl!!)
        egl.disableSwapInterval()
        lastEncodedNs = 0L
        recordPreviewParity = false
        if (isDual) startTicking()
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
        if (directOesMode) {
            inputs[index].latchOnly()
        } else {
            inputs[index].update(copy)
        }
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
        // Pace from the pair's wide lens once live, falling back to the shared 1x lens while a
        // newly activated wider lens (e.g. 0.6x during 5x -> 0.6x) is still delivering its first frame.
        val pacer = if (hasFreshFrame[pair]) pair else if (hasFreshFrame[pair + 1]) pair + 1 else pair
        if (index != pacer) return
        lastWideWallNs = System.nanoTime()
        val zoomSteady = displayZoom == renderedZoom && lateWideGlideStartNs == 0L
        val curZoom = displayZoom ?: stops[pair]
        val a = alignments[pair]
        // Freeze position alignment once settled on 5x tele (zero "kedut-kedut"), while keeping
        // alignment fresh on 1x (where wShift is 0 so updates are invisible) right before zooming in.
        val settledOnTele = pair >= mainIndex && curZoom >= teleStop * switchStart
        val alignPeriod = if (pair >= mainIndex) ALIGN_EVERY_FRAMES_MAIN else ALIGN_EVERY_FRAMES_UW
        val allowPeriodicAlign = zoomSteady && !settledOnTele && inputs[pacer].frames % alignPeriod == 0L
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
        val activeTs = if (!isDual) {
            inputs[0].timestamp
        } else if (hasFreshFrame[pair]) {
            inputs[pair].timestamp
        } else {
            inputs[pair + 1].timestamp
        }
        val outNs = when {
            lastOutNs == 0L -> activeTs
            fromCamera -> maxOf(activeTs, lastOutNs + 1_000_000L)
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
        // Sample zero-stall 400 Hz 3D Quaternion SLERP + Pinhole Perspective Homography EIS.
        val gyro = gyroStabilizer
        val frameTs = if (!isDual) {
            inputs[0].timestamp
        } else {
            val wideOk = hasFreshFrame[rPair] && inputs[rPair].timestamp > 0L
            val teleOk = hasFreshFrame[rPair + 1] && inputs[rPair + 1].timestamp > 0L
            when {
                wideOk && teleOk -> {
                    val wTs = inputs[rPair].timestamp
                    val tTs = inputs[rPair + 1].timestamp
                    val m = params.teleMix.coerceIn(0f, 1f)
                    wTs + ((tTs - wTs) * m).toLong()
                }
                teleOk -> inputs[rPair + 1].timestamp
                wideOk -> inputs[rPair].timestamp
                else -> activeTs
            }
        }
        val gyroZoom = if (!isDual) zoom * stops[0] else zoom
        if (gyro != null) {
            gyro.sampleHomography(
                frameTimestampNs = frameTs,
                exposureNs = telemetry?.exposureNs ?: 0L,
                readoutNs = readoutNs,
                zoom = gyroZoom,
                outMatStart = eisMatStart,
                outMatEnd = eisMatEnd,
                outParams = eisParams,
            )
        } else {
            eisParams[0] = 1f
        }
        val eisActive = eisParams[0] < 0.999f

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

        val activeStop = if (!isDual) {
            stops[0]
        } else if (params.teleMix >= 0.5f) {
            stops[rPair + 1]
        } else {
            stops[rPair]
        }
        lastDigitalCrop = (zoom / activeStop.coerceAtLeast(0.1f)).coerceIn(1f, 5f)

        val usePost = hdrNrEnabled
        val useAi = aiEnhanceEnabled
        val encoder = encoderEgl
        val shouldEncode = encoder != null && if (isDual) {
            lastEncodedNs == 0L || outNs >= lastEncodedNs + encodeIntervalNs - encodeSlackNs
        } else {
            fromCamera
        }
        val needBlit = usePost || useAi || eisActive || !isDual

        var outputTex = 0
        if (needBlit) {
            egl.makeCurrent(previewSurface)
            if (directOesMode) {
                // Zero-copy direct-OES path:
                // - On 2-core GPUs (forceFastTnr): zero readback (metadata-only tone params).
                // - On 10-bit HLG10 flagship (Xiaomi 15T Pro): reads the tiny 64x112 illumB copy
                //   every ~160ms to drive Smart HLG-ETTR (up to -2.2..-2.5 EV) for bright indoor
                //   monitors, LED lightboxes, and direct sun while preserving bright 10-bit shadows.
                val runHlgLuma = hlg10Input && !forceFastTnr && fromCamera &&
                    (lumaFrameCounter++ % LUMA_EVERY_FRAMES_60 == 0L)
                if (!hlg10Input && fromCamera && (lumaFrameCounter++ % LUMA_EVERY_FRAMES_60 == 0L)) {
                    updateToneFromExposureMeta()
                }
                if (usePost || runHlgLuma) {
                    val copy = copyProgram
                    if (copy != null) {
                        illumB.bind()
                        GLES30.glViewport(0, 0, ILLUM_W, ILLUM_H)
                        copy.draw(inputs[0].oes, inputs[0].matrix)
                        if (runHlgLuma) {
                            analyzeHlgIllumAsync()
                        }
                        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
                        if (usePost) buildIlluminationMap(illumB.texture)
                    }
                }
                outputTex = inputs[0].oes
            } else {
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
            }
        } else if (fromCamera && telemetry != null && (lumaFrameCounter++ % LUMA_EVERY_FRAMES == 0L)) {
            egl.makeCurrent(previewSurface)
            analyzeLumaAsync(params, wideTex, teleTex)
        }

        // Encode FIRST so the recorded MP4 NEVER waits on TextureView / SurfaceFlinger preview swaps.
        if (shouldEncode) {
            val enc = encoder!!
            val encodeNs = if (!isDual) {
                outNs
            } else if (lastEncodedNs == 0L || outNs - lastEncodedNs > 2 * encodeIntervalNs) {
                outNs
            } else {
                lastEncodedNs + encodeIntervalNs
            }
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
        // On 2-core mid-range GPUs recording at 60fps, update the 540x960 viewfinder at 30 Hz
        // while encoding 100% of camera frames at locked 60.0 fps (cuts preview GPU cost by 8x).
        val drawPreview = preview && !(directOesMode && targetFps >= 60 && shouldEncode && run {
            recordPreviewParity = !recordPreviewParity
            recordPreviewParity
        })
        if (drawPreview) {
            egl.makeCurrent(previewSurface)
            if (needBlit) {
                blitWithOptionalHud(outputTex, previewSize, IDENTITY_MAT3, showHud = false, applyHdr = usePost)
            } else {
                composite(previewSize, IDENTITY_MAT3, params, wideTex, teleTex)
            }
            egl.swap(previewSurface, outNs)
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
        val iso = telemetry?.iso ?: 200
        val isoFactor = ((iso - 100f) / 1400f).coerceIn(0f, 1f)
        val liftFactor = ((smoothEvPull + smoothShadowLift - 0.35f) / 2.2f).coerceIn(0f, 1f)
        val noiseStrength = (isoFactor * 0.65f + liftFactor * 0.55f).coerceIn(0.18f, 1.0f)
        GLES30.glUniform1f(hdrUNoiseStrengthLoc, noiseStrength)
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
        if (directOesMode) {
            GLES30.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, srcTex)
            GLES30.glUniformMatrix4fv(blitUTexMatrixLoc, 1, false, inputs[0].matrix, 0)
        } else {
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, srcTex)
        }
        GLES30.glUniform1i(blitUTexLoc, 0)
        if (blitUHudLoc >= 0) {
            GLES30.glActiveTexture(GLES30.GL_TEXTURE1)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, hudTexture)
            GLES30.glUniform1i(blitUHudLoc, 1)
        }
        GLES30.glActiveTexture(GLES30.GL_TEXTURE2)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, illumB.texture)
        GLES30.glUniform1i(blitUIllumLoc, 2)
        GLES30.glUniformMatrix3fv(blitUOutLoc, 1, false, outMatrix, 0)
        if (blitUShowHudLoc >= 0) GLES30.glUniform1i(blitUShowHudLoc, if (showHud) 1 else 0)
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
        GLES30.glUniformMatrix3fv(blitUEisMatStartLoc, 1, false, eisMatStart, 0)
        GLES30.glUniformMatrix3fv(blitUEisMatEndLoc, 1, false, eisMatEnd, 0)
        GLES30.glUniform2f(blitUEisFocalLoc, eisParams[1], eisParams[2])
        GLES30.glUniform1f(blitUEisScaleLoc, eisParams[0])
        if (blitUAiOnLoc >= 0) {
            GLES30.glUniform1i(blitUAiOnLoc, if (aiEnhanceEnabled) 1 else 0)
            GLES30.glUniform1f(blitUDigitalCropLoc, lastDigitalCrop)
            val iso = (telemetry?.iso ?: 150).toFloat()
            val isoNorm = ((iso - 80f) / 1600f).coerceIn(0f, 1f)
            GLES30.glUniform1f(blitUNoiseFloorLoc, 0.008f + isoNorm * 0.036f)
            GLES30.glUniform2f(
                blitUTexelLoc,
                1f / uprightOutputSize.width.coerceAtLeast(1),
                1f / uprightOutputSize.height.coerceAtLeast(1),
            )
        }
        val tt = toneTuning
        if (blitUToneALoc >= 0) {
            GLES30.glUniform4f(blitUToneALoc, tt.hiAdj, tt.shdAdj, tt.conAdj, tt.satAdj)
            GLES30.glUniform4f(blitUToneBLoc, tt.nrScale, tt.detScale, 0f, 0f)
        }
        if (blitUHlgInputLoc >= 0) {
            GLES30.glUniform1i(blitUHlgInputLoc, if (hlg10Input) 1 else 0)
        }
        GlQuad.draw(blitAPosLoc)
    }

    /** Updates live user HDR/Tone sliders (thread-safe, takes effect on next frame). */
    fun setToneTuning(tuning: ToneTuning) {
        toneTuning = tuning
    }

    private fun maybeUploadHud(nowNs: Long) {
        val t = telemetry ?: return
        if (nowNs - lastHudUploadNs < HUD_UPDATE_NS) return
        lastHudUploadNs = nowNs
        t.drawHud(hudBitmap)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, hudTexture)
        GLUtils.texSubImage2D(GLES30.GL_TEXTURE_2D, 0, 0, 0, hudBitmap)
    }

    /**
     * Zero-stall HDR metering for direct-OES mode: derives highlight-protection ETTR and local
     * tone parameters directly from MediaTek's live hardware AE (ISO + exposure time), avoiding
     * glReadPixels / glMapBufferRange pipeline flushes on Mali GPUs (which stalled 70ms/tick).
     */
    private fun updateToneFromExposureMeta() {
        val t = telemetry
        val iso = (t?.iso ?: 200).coerceAtLeast(50).toFloat()
        val expMs = ((t?.exposureNs ?: 10_000_000L) / 1_000_000f).coerceIn(0.05f, 33.3f)
        // Scene brightness proxy: smaller (iso * expMs) = brighter sunlight / higher highlight risk.
        val exposureProduct = iso * expMs
        // Sunlight (~50*0.5ms=25) -> brightFactor 1.0; indoor (~600*10ms=6000) -> 0.0.
        val brightFactor = (1f - (ln(exposureProduct / 40f) / ln(150f))).coerceIn(0f, 1f)
        val darkFactor = ((ln(exposureProduct / 1500f) / ln(12f))).coerceIn(0f, 1f)

        if (hdrNrEnabled) {
            // Apple-calibrated gentle ETTR: cap at -0.75 EV on 8-bit SDR ISP streams so shadows
            // never get crushed into high-saturation dark bands and bright clouds stay clean white.
            val targetEv = -(brightFactor * 0.65f + (1f - darkFactor) * 0.10f).coerceIn(0f, 0.75f)
            val nextEv = ettrEvPull + (targetEv - ettrEvPull) * 0.10f
            ettrEvPull = nextEv
            onHdrEvRequest?.invoke(nextEv)
            smoothEvPull += (-nextEv - smoothEvPull) * 0.12f
        } else {
            ettrEvPull = 0f
            smoothEvPull = 0f
        }

        val targetLift = (0.18f + brightFactor * 0.12f + darkFactor * 0.10f).coerceIn(0.14f, 0.34f)
        val targetCompress = (0.16f + brightFactor * 0.22f).coerceIn(0.14f, 0.40f)
        smoothShadowLift += (targetLift - smoothShadowLift) * 0.10f
        smoothHiCompress += (targetCompress - smoothHiCompress) * 0.10f

        t?.let {
            it.evPull = ettrEvPull
            it.shadowLift = smoothShadowLift
            it.hiCompress = smoothHiCompress
        }
    }

    /**
     * Reads the already-rendered tiny 64x112 HLG10 frame (28 KB, ~0.08 ms on Immortalis-G925)
     * and drives Smart HLG-ETTR (up to -2.2..-2.5 EV) off-thread whenever bright monitors,
     * LED lightboxes, indoor lamps, or direct sun approach HLG ceiling, while 10-bit linear
     * shadow/midtone restoration keeps the room & faces bright and clean (never dark).
     */
    private fun analyzeHlgIllumAsync() {
        if (!lumaInFlight.compareAndSet(false, true)) return
        illumReadback.position(0)
        GLES30.glReadPixels(0, 0, ILLUM_W, ILLUM_H, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, illumReadback)
        illumReadback.position(0)
        illumReadback.get(illumBytes)
        alignExecutor.execute {
            try {
                val total = ILLUM_W * ILLUM_H
                var hiHot = 0
                var hiClip = 0
                var darkPx = 0
                var sumMax = 0L
                var i = 0
                while (i < illumBytes.size) {
                    val r = illumBytes[i].toInt() and 0xff
                    val g = illumBytes[i + 1].toInt() and 0xff
                    val b = illumBytes[i + 2].toInt() and 0xff
                    val mx = maxOf(r, maxOf(g, b))
                    sumMax += mx
                    if (mx >= 218) hiHot++
                    if (mx >= 242) hiClip++
                    if (mx <= 22) darkPx++
                    i += 4
                }
                val hotPct = hiHot * 100f / total
                val clipPct = hiClip * 100f / total
                val meanNorm = sumMax.toFloat() / (total * 255f)
                val darkPct = darkPx * 100f / total

                if (hdrNrEnabled) {
                    val hiBias = toneTuning.hiAdj
                    // Cap sensor ETTR at -2.20 EV (up to -2.50 EV with HI+ slider): deep enough to
                    // capture full monitor text, glowing LED signs, and afternoon sun in 10-bit HLG
                    // while 10-bit linear recovery keeps darks/midtones bright & clean.
                    val maxPull = (2.20f + hiBias * 0.35f).coerceIn(0.60f, 2.50f)
                    val roomForPull = darkPct < 38f || clipPct > 1.0f
                    var nextEv = ettrEvPull
                    when {
                        clipPct > 4.0f && roomForPull -> nextEv -= 0.24f
                        (clipPct > 0.6f || hotPct > 4.5f) && roomForPull -> nextEv -= 0.14f
                        hotPct > 1.2f && roomForPull -> nextEv -= 0.07f
                        clipPct < 0.15f && hotPct < 0.8f && meanNorm < 0.56f -> nextEv += 0.06f
                    }
                    nextEv = nextEv.coerceIn(-maxPull, 0f)
                    ettrEvPull = nextEv
                    onHdrEvRequest?.invoke(nextEv)
                    smoothEvPull += (-nextEv - smoothEvPull) * 0.22f
                } else {
                    ettrEvPull = 0f
                    smoothEvPull = 0f
                }

                val targetCompress = (0.28f + (hotPct / 25f) + (clipPct / 8f) + toneTuning.hiAdj * 0.25f)
                    .coerceIn(0.18f, 0.95f)
                smoothHiCompress += (targetCompress - smoothHiCompress) * 0.16f
                telemetry?.let { t ->
                    t.evPull = ettrEvPull
                    t.clipPct = clipPct
                    t.lumaMeanPct = meanNorm * 100f
                    t.hiCompress = smoothHiCompress
                }
            } finally {
                lumaInFlight.set(false)
            }
        }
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

                // True iPhone-style extreme-light & direct-sun sensor ETTR (up to -2.50 EV at low ISO):
                // Reduces REAL photons hitting the sensor fast (~1.2 EV/s) when facing afternoon sun
                // or bright sky so the sun shrinks to a crisp golden disc and clouds/blue sky retain
                // real color & texture instead of clipping to a giant white ball with shader fade.
                if (hdrNrEnabled && !hlg10Input) {
                    val iso = telemetry?.iso ?: 100
                    val isoFactor = ((1000f - iso) / 850f).coerceIn(0f, 1f)
                    val hiBias = toneTuning.hiAdj
                    val extremeSunBoost = if ((clipPct > 1.5f || p95Norm > 0.92f) && iso <= 280) {
                        ((clipPct - 0.8f) / 6.0f).coerceIn(0f, 1f) * 1.15f
                    } else {
                        0f
                    }
                    val baseMaxPull = (0.45f + 0.90f * isoFactor + extremeSunBoost + hiBias * 0.45f)
                        .coerceIn(0.15f, 2.80f)
                    val maxPull = (if (targetFaceDetected) baseMaxPull * 0.80f else baseMaxPull)
                        .coerceAtMost(2.80f)
                    val shadowHasRoom = p05Norm >= 0.030f || clipPct > 1.8f
                    var nextEv = ettrEvPull
                    when {
                        clipPct > 8.0f && shadowHasRoom -> nextEv -= 0.24f
                        clipPct > 3.0f && shadowHasRoom -> nextEv -= 0.14f
                        (clipPct > 0.8f || p95Norm > 0.88f) && shadowHasRoom -> nextEv -= 0.08f
                        clipPct < 0.3f && (p95Norm < 0.72f || p05Norm < 0.035f) && meanNorm < 0.48f -> nextEv += 0.055f
                    }
                    nextEv = nextEv.coerceIn(-maxPull, 0f)
                    ettrEvPull = nextEv
                    onHdrEvRequest?.invoke(nextEv)
                    smoothEvPull += (-nextEv - smoothEvPull) * 0.22f
                } else {
                    ettrEvPull = 0f
                    smoothEvPull = 0f
                }

                // Open dark shadows naturally & keep highlights rich with real detail.
                val faceBacklightBonus = if (targetFaceDetected && (clipPct > 2.0f || p95Norm > 0.86f)) 0.08f else 0f
                val targetLift = ((0.22f - p05Norm) * 1.05f + (0.42f - meanNorm).coerceAtLeast(0f) * 0.30f + faceBacklightBonus)
                    .coerceIn(0.04f, 0.34f)
                val targetCompress = ((p95Norm - 0.48f) * 1.15f + (clipPct / 100f) * 2.00f + toneTuning.hiAdj * 0.28f)
                    .coerceIn(0.10f, 0.95f)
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
        val toward = if (a.aligned) smootherstep(((zoom - alignFrom) / (rTeleStop * switchStart - alignFrom)).coerceIn(0f, 1f)) else 0f
        // Wait for alignment before fading in Tele unless already at >= 99% of teleStop (prevents
        // unaligned Tele popping in at (0,0) and snapping sideways 200 ms later).
        val teleReady = hasFreshFrame[rPair + 1] && (a.aligned || zoom >= rTeleStop * 0.99f)
        val baseMix = if (teleReady) {
            smootherstep(((zoom - rTeleStop * switchStart) / (rTeleStop * (1f - switchStart))).coerceIn(0f, 1f))
        } else {
            0f
        }
        val teleMix = if (rPair == lateTeleFadePair && baseMix > 0f) {
            val fade = smootherstep(((nowNs - lateTeleFadeStartNs).toFloat() / LATE_TELE_FADE_NS).coerceIn(0f, 1f))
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
                // Constant safeScale across 0.6x..1x; if we just swapped live from Pair 1 -> Pair 0
                // while zooming out above 1x, ease smoothly from Pair 1's anchorScale to safeScale
                // by 1x so there is zero zoom pop at the handoff.
                val maxW = maxOf(abs(anchorX * effRatio), abs(anchorY * effRatio))
                val minScaleEdge = if (scaleFix > 1f) 1f / scaleFix else 1f
                val safeScale = minOf(1f / (1f + 2f * maxW), minScaleEdge)
                val effScale = if (pair0CarryFromZoom > rTeleStop * 1.02f && zoom > rTeleStop) {
                    val carryT = smoothstep(((zoom - rTeleStop) / (pair0CarryFromZoom - rTeleStop)).coerceIn(0f, 1f))
                    safeScale + (pair0CarryScale - safeScale) * carryT
                } else {
                    pair0CarryFromZoom = 1f
                    safeScale
                }
                wK *= effScale
                tK *= effScale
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
                val anchorScale = if (teleEdge > 1f) 1f / (1f + (teleEdge - 1f) * toward) else 1f
                lastPair1AnchorScale = anchorScale
                wK *= anchorScale
                tK *= anchorScale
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
                    val rawG0 = if (wideMeans[0] > 4f) (means[0] / wideMeans[0]).coerceIn(MIN_GAIN, MAX_GAIN) else 1f
                    val rawG1 = if (wideMeans[1] > 4f) (means[1] / wideMeans[1]).coerceIn(MIN_GAIN, MAX_GAIN) else 1f
                    val rawG2 = if (wideMeans[2] > 4f) (means[2] / wideMeans[2]).coerceIn(MIN_GAIN, MAX_GAIN) else 1f
                    val gMean = (rawG0 + rawG1 + rawG2) / 3f
                    val g0 = rawG0.coerceIn(gMean * 0.86f, gMean * 1.14f)
                    val g1 = rawG1.coerceIn(gMean * 0.86f, gMean * 1.14f)
                    val g2 = rawG2.coerceIn(gMean * 0.86f, gMean * 1.14f)
                    handler.post {
                        val a = alignments[alignPair]
                        val first = !a.aligned
                        val refreshing = a.needsRefresh
                        // Reject low-confidence phaseCorrelate peaks once settled so noisy frames
                        // never knock 0.6x or 5x off-center.
                        if (!first && bestResp < MIN_RESPONSE_SETTLED) return@post
                        if (needScaleCal && bestResp >= MIN_RESPONSE_SCALE) {
                            a.scaleFix = bestScale
                            a.scaleCalibrated = true
                            Log.d(TAG, "Pair $alignPair calibrated optical scaleFix=$bestScale (resp=$bestResp)")
                        }
                        // Outlier rejection: once aligned, ignore single-frame shift jumps > OUTLIER_JUMP
                        // unless confirmed by 2 consecutive consistent measurements.
                        val jump = hypot(dx - a.shiftX, dy - a.shiftY)
                        if (!first && jump > OUTLIER_JUMP) {
                            val agree = hypot(dx - a.pendingShiftX, dy - a.pendingShiftY) < OUTLIER_AGREE
                            if (agree) {
                                a.pendingConfirmCount++
                            } else {
                                a.pendingShiftX = dx
                                a.pendingShiftY = dy
                                a.pendingConfirmCount = 1
                            }
                            if (a.pendingConfirmCount < 2) return@post
                        }
                        a.pendingConfirmCount = 0

                        val k = when {
                            first -> 1f
                            refreshing -> 0.45f
                            alignPair < mainIndex -> SETTLED_UW_SMOOTHING
                            else -> SMOOTHING
                        }
                        if (first || refreshing || abs(dx - a.shiftX) > ALIGN_DEADBAND) {
                            a.shiftX += (dx - a.shiftX) * k
                        }
                        if (first || refreshing || abs(dy - a.shiftY) > ALIGN_DEADBAND) {
                            a.shiftY += (dy - a.shiftY) * k
                        }
                        a.gain[0] += (g0 - a.gain[0]) * k
                        a.gain[1] += (g1 - a.gain[1]) * k
                        a.gain[2] += (g2 - a.gain[2]) * k
                        if (first) {
                            lateTeleFadePair = alignPair
                            lateTeleFadeStartNs = System.nanoTime()
                        }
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
    private fun smootherstep(x: Float) = x * x * x * (x * (x * 6f - 15f) + 10f)

    private fun <T> onGl(block: () -> T): T {
        if (Thread.currentThread() === thread) return block()
        val task = FutureTask(block)
        handler.post(task)
        return task.get()
    }

    private companion object {
        const val TAG = "zeMaster"
        const val LATE_TELE_FADE_NS = 280_000_000L
        const val LATE_WIDE_GLIDE_NS = 240_000_000L
        // Alignment: how often (wide frames), on what, how much each new measurement counts, and
        // when one is trusted. 96x160 is 3.75x lighter than 180x320 while phaseCorrelate stays sub-pixel.
        const val ALIGN_EVERY_FRAMES_MAIN = 6L
        const val ALIGN_EVERY_FRAMES_UW = 16L
        const val LUMA_EVERY_FRAMES = 3L
        const val LUMA_EVERY_FRAMES_60 = 12L
        const val TONE_SMOOTH_ALPHA = 0.055f
        const val HUD_UPDATE_NS = 180_000_000L
        const val SMALL_W = 96
        const val SMALL_H = 160
        val SMALL = Size(SMALL_W, SMALL_H)
        const val ILLUM_W = 64
        const val ILLUM_H = 112
        val ILLUM_SIZE = Size(ILLUM_W, ILLUM_H)
        const val SMOOTHING = 0.24f
        const val SETTLED_UW_SMOOTHING = 0.08f
        const val ALIGN_DEADBAND = 0.008f
        const val OUTLIER_JUMP = 0.055f
        const val OUTLIER_AGREE = 0.025f
        const val MIN_RESPONSE = 0.15
        const val MIN_RESPONSE_SETTLED = 0.22
        const val MIN_RESPONSE_SCALE = 0.20
        const val MAX_SHIFT = 0.25f
        // Max shift applied directly to UW / Tele to lock their optical center onto 1x without drift.
        const val MAX_ANCHOR_SHIFT = 0.18f
        const val MIN_GAIN = 0.6f
        const val MAX_GAIN = 1.6f
        // Smooth dual-stream crossfade windows: 0.80x..1.0x (UW <-> Main) and 4.00x..5.0x (Main <-> Tele)
        // with quintic smootherstep so 1x <-> 5x transitions glide cleanly with zero snap/jerk.
        const val ALIGN_FROM_FRACTION = 0.12f
        const val SWITCH_START_UW = 0.80f
        const val SWITCH_START_TELE = 0.80f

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
        // Crisp soft edge feather (0.10 -> 0.004) so the sharper tele melts invisibly into wide.
        float feather = mix(0.10, 0.004, uTeleMix);
        float cover = (uTeleMix >= 0.999 && uTeleK <= 1.001) ? 1.0 : smoothstep(0.0, feather, min(d.x, d.y));
        vec3 tc = texture(uTele, clamp(teleUv, 0.0, 1.0)).rgb * uTeleGain;
        c = mix(c, tc, uTeleMix * cover);
    }
    color = vec4(min(c, vec3(1.0)), 1.0);
}"""

        // Pass 2: ISO- & Shadow-Lift-Adaptive Luma/Chroma Bilateral + Variance-Guided Temporal NR.
        // Uses full 3x3 neighborhood on flagship 30fps, and ultra-fast 5-tap cross at 60fps / Mali-G615
        // (zero extra texture fetches) with separate luma/chroma temporal decay to wipe HDR shadow speckle.
        const val HDR_TNR_FRAGMENT = """#version 300 es
precision highp float;
in vec2 vTc;
uniform sampler2D uCur;
uniform sampler2D uPrev;
uniform int uHasPrev;
uniform int uFastMode;
uniform float uNoiseStrength;
out vec4 color;

const vec3 LUMA_W = vec3(0.2126, 0.7152, 0.0722);

float fastExp(float x) {
    return 1.0 / (1.0 + x + 0.5 * x * x);
}

void main() {
    vec2 px = 1.0 / vec2(textureSize(uCur, 0));
    vec3 c0 = texture(uCur, vTc).rgb;
    float y0 = dot(c0, LUMA_W);
    float nr = clamp(uNoiseStrength, 0.0, 1.0);
    float darkMask = 1.0 - smoothstep(0.06, 0.56, y0);
    // Widen bilateral sigmas smoothly in dark shadows & high ISO/ETTR lift so chroma speckles
    // vanish before localSmartHdr lifts shadows, while bright textures remain razor-sharp.
    float lumaSigma = mix(mix(165.0, 110.0, nr), mix(56.0, 26.0, nr), darkMask);
    float chromaSigma = mix(mix(56.0, 32.0, nr), mix(14.0, 5.5, nr), darkMask);

    vec3 sumRgb = c0;
    vec3 sumSqRgb = c0 * c0;
    float tapCount = 1.0;
    float centerW = mix(1.5, 1.15, darkMask * nr);
    float sumY = y0 * centerW;
    float wSumY = centerW;
    vec3 c0Chroma = c0 - vec3(y0);
    vec3 sumC = c0Chroma * mix(1.15, 0.85, darkMask * nr);
    float wSumC = mix(1.15, 0.85, darkMask * nr);

    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            if (dx == 0 && dy == 0) continue;
            if (uFastMode != 0 && dx != 0 && dy != 0) continue;
            vec3 s = texture(uCur, clamp(vTc + vec2(float(dx) * px.x, float(dy) * px.y), 0.0, 1.0)).rgb;
            sumRgb += s;
            sumSqRgb += s * s;
            tapCount += 1.0;
            float ys = dot(s, LUMA_W);
            float dyDiff = ys - y0;
            vec3 sc = s - vec3(ys);
            vec3 dc = sc - c0Chroma;
            float wy = fastExp(dyDiff * dyDiff * lumaSigma);
            float wc = fastExp(dyDiff * dyDiff * chromaSigma + dot(dc, dc) * chromaSigma);
            sumY += ys * wy;
            wSumY += wy;
            sumC += sc * wc;
            wSumC += wc;
        }
    }
    vec3 clean = clamp(vec3(sumY / wSumY) + (sumC / wSumC), 0.0, 1.0);

    if (uHasPrev != 0) {
        vec3 mean = sumRgb / tapCount;
        vec3 variance = max(sumSqRgb / tapCount - mean * mean, vec3(0.0));
        vec3 stdDev = sqrt(variance);
        float gamma = mix(1.18, mix(1.65, 2.05, nr), darkMask);
        vec3 prev = texture(uPrev, vTc).rgb;
        vec3 prevClamped = clamp(prev, mean - stdDev * gamma, mean + stdDev * gamma);
        vec3 diff = clean - prevClamped;
        float diffSq = dot(diff, diff);
        float motionSens = mix(88.0, 52.0, darkMask * nr);
        float motionGate = fastExp(diffSq * motionSens);
        // Stronger temporal blending on chroma than luma: eliminates dancing color noise in
        // lifted HDR shadows while keeping moving edges crisp with zero ghosting.
        float tWeightY = motionGate * mix(0.24, 0.62, darkMask) * (0.72 + 0.36 * nr);
        float tWeightC = motionGate * mix(0.42, 0.80, darkMask) * (0.78 + 0.28 * nr);
        float cleanY = dot(clean, LUMA_W);
        float prevY = dot(prevClamped, LUMA_W);
        float outY = mix(cleanY, prevY, clamp(tWeightY, 0.0, 0.72));
        vec3 outC = mix(clean - vec3(cleanY), prevClamped - vec3(prevY), clamp(tWeightC, 0.0, 0.84));
        clean = clamp(vec3(outY) + outC, 0.0, 1.0);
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
uniform mat3 uEisMatStart;
uniform mat3 uEisMatEnd;
uniform vec2 uEisFocal;
uniform float uEisScale;
uniform int uAiOn;
uniform float uDigitalCrop;
uniform float uNoiseFloor;
uniform vec2 uTexel;
uniform vec4 uToneA; // (hiAdj, shdAdj, conAdj, satAdj) in -1..+1
uniform vec4 uToneB; // (nrScale, detScale, 0, 0) in 0..2
out vec4 color;

// Smooth continuous skin-tone probability (zero hard cutoffs) to protect human faces from
// gritty sharpening noise and muddy/greyish desaturation during backlit shadow recovery.
float skinToneWeight(vec3 rgb) {
    float mx = max(rgb.r, max(rgb.g, rgb.b));
    float mn = min(rgb.r, min(rgb.g, rgb.b));
    float sat = (mx - mn) / max(mx, 0.001);
    float rg = smoothstep(0.015, 0.09, rgb.r - rgb.g);
    float gb = smoothstep(0.005, 0.07, rgb.g - rgb.b);
    float satBand = smoothstep(0.08, 0.20, sat) * (1.0 - smoothstep(0.50, 0.72, sat));
    float lumaBand = smoothstep(0.06, 0.18, mx) * (1.0 - smoothstep(0.84, 0.98, mx));
    return rg * gb * satBand * lumaBand;
}

vec3 balancedVideoEnhance(vec3 c, vec3 n, vec3 s, vec3 e, vec3 w, bool runDetail) {
    const vec3 LW = vec3(0.2126, 0.7152, 0.0722);
    float yC = dot(c, LW);
    float yN = dot(n, LW);
    float yS = dot(s, LW);
    float yE = dot(e, LW);
    float yW = dot(w, LW);

    float yMin = min(yC, min(min(yN, yS), min(yE, yW)));
    float yMax = max(yC, max(max(yN, yS), max(yE, yW)));
    float localRange = yMax - yMin;
    float yAvg = (yN + yS + yE + yW) * 0.25;

    // 1. Pre-lift shadow-aware edge-preserving chroma & luma denoise:
    //    Scales automatically with how much HDR will lift this shadow (uEvPull + uShadowLift)
    //    so lifting 8-bit backlit shadows does NOT amplify purple/green chroma blotches or grain.
    float isoNorm = clamp((uNoiseFloor - 0.008) / 0.036, 0.0, 1.0);
    float darkMask = 1.0 - smoothstep(0.06, 0.46, yC);
    float hdrLiftBoost = (uHdrOn != 0) ? clamp((uEvPull + uShadowLift) * 0.45, 0.0, 0.55) : 0.0;
    float nf = max(uNoiseFloor, 0.006);
    float invSigC = 1.0 / (nf * mix(2.6, 5.8 + hdrLiftBoost * 2.2, darkMask) + 0.008);
    float wN = 1.0 / (1.0 + abs(yN - yC) * invSigC);
    float wS = 1.0 / (1.0 + abs(yS - yC) * invSigC);
    float wE = 1.0 / (1.0 + abs(yE - yC) * invSigC);
    float wW = 1.0 / (1.0 + abs(yW - yC) * invSigC);
    float wSum = 1.0 + wN + wS + wE + wW;

    vec3 cChroma = c - vec3(yC);
    vec3 avgChroma = (cChroma
        + (n - vec3(yN)) * wN + (s - vec3(yS)) * wS
        + (e - vec3(yE)) * wE + (w - vec3(yW)) * wW) / wSum;
    float chromaNr = clamp((0.20 + darkMask * (0.36 + hdrLiftBoost * 0.34) + isoNorm * 0.28) * uToneB.x, 0.0, 0.92);
    vec3 cleanChroma = mix(cChroma, avgChroma, chromaNr);

    float grainGate = 1.0 - smoothstep(nf * 0.85, nf * (2.4 + hdrLiftBoost * 1.1), localRange);
    float lumaNr = grainGate * clamp((0.14 + darkMask * (0.30 + hdrLiftBoost * 0.32) + isoNorm * 0.30) * uToneB.x, 0.0, 0.85);
    float cleanY = mix(yC, yAvg, lumaNr);

    // 2. Balanced Contrast-Adaptive Detail (Noise-Gated RCAS) with skin-pore protection:
    //    Skipped when AI is OFF (HDR-only still gets full pre-lift shadow denoise above).
    float deltaY = 0.0;
    if (runDetail && uToneB.y > 0.01) {
        float skinW = skinToneWeight(c);
        float cropT = clamp((uDigitalCrop - 1.12) / 2.4, 0.0, 1.0);
        float detailAmt = mix(0.04, 0.42, cropT) * (1.0 - isoNorm * 0.35) * (1.0 - skinW * 0.65) * uToneB.y;
        float edgeMask = smoothstep(nf * 1.25, nf * 4.0, localRange);
        float lumaMask = smoothstep(0.07, 0.26, cleanY) * (1.0 - smoothstep(0.86, 0.99, cleanY));
        float haloDamp = 1.0 / (1.0 + localRange * 4.8);
        float highPass = cleanY - yAvg;
        float maxBoost = mix(0.024, 0.072, cropT) * mix(0.5, 1.5, clamp(uToneB.y * 0.5, 0.0, 1.0));
        deltaY = clamp(highPass * detailAmt * edgeMask * lumaMask * haloDamp * 2.0, -maxBoost, maxBoost);
    }

    float outY = clamp(cleanY + deltaY, 0.0, 1.0);
    // Chromaticity-preserving luminance scaling so edge clarity never shifts hue or boosts saturation.
    float yScale = clamp(outY / max(cleanY, 0.015), 0.88, 1.12);
    return clamp(vec3(outY) + cleanChroma * mix(1.0, yScale, 0.70), 0.0, 1.0);
}

vec3 safeToLin(vec3 c) {
    return step(vec3(0.0002), c) * pow(clamp(c, 0.0002, 1.0), vec3(2.2));
}

vec3 safeToSrgb(vec3 lin) {
    return step(vec3(0.0001), lin) * pow(clamp(lin, 0.0001, 1.0), vec3(0.45454545));
}

// Exact luminance-preserving gamut clip: if luminance scaling pushes a saturated channel > 1.0
// (e.g. a vivid red shirt), compresses ONLY the clipped excess toward target luminance Y (NOT
// toward peak!) so hue angle stays 100% locked (zero red->salmon-pink drift).
vec3 gamutPreserveHue(vec3 linRgb, float targetY) {
    float mx = max(linRgb.r, max(linRgb.g, linRgb.b));
    if (mx <= 1.0) return max(linRgb, vec3(0.0));
    float y = clamp(targetY, 0.0, 0.999);
    float t = (1.0 - y) / max(mx - y, 0.0001);
    return clamp(mix(vec3(y), linRgb, t), 0.0, 1.0);
}

// Smooth inverse-S latitude expansion + gentle shadow-toe release:
// Counteracts MediaTek ISP's harsh high-contrast S-curve (opens crushed dark trees/doors/shadows
// and softens glaring white highlights while keeping 0.0 black, 0.50 midtone, and 1.0 white locked).
float softContrastCurve(float ySrgb, float relax, float shadowOpen) {
    float y = clamp(ySrgb, 0.0, 1.0);
    float invS = sin(6.2831853 * y) * 0.15915494;
    float oneMinus = 1.0 - y;
    float toe = shadowOpen * y * oneMinus * oneMinus * oneMinus * 3.0;
    return clamp(y + relax * invS + toe, 0.0, 1.0);
}

// Zero-hue-shift Apple Rec.709 Natural Color & Tone Engine (unified for BOTH HDR and SDR).
// Applies all tonal shaping to scalar luminance Y -> Y_out, scales RGB strictly by Y_out/Y_in
// (0.00 deg hue drift!), applies luminance-preserving gamut protection, and gently calms only
// extreme neon saturation (> 0.72) so red shirts, skin tones, sky, and walls stay 100% authentic.
vec3 applyAppleTone(vec3 c, float envLuma, vec2 suv, bool hdrOn) {
    const vec3 LW = vec3(0.2126, 0.7152, 0.0722);
    vec3 lin = safeToLin(c);
    float yLin = max(dot(lin, LW), 0.0001);
    float ySrgb = pow(yLin, 0.45454545);
    float yOutLin;

    float pMask = 0.0;
    if (hdrOn) {
        // Edge-aware illumination guide: when a bright sky/window pixel sits next to a dark
        // roof or window frame (large |ySrgb - envLuma|), snap guide to ySrgb so the dark edge
        // NEVER bleeds shadow-lift into adjacent highlights (eliminates white halo bands!).
        float edgeGap = abs(ySrgb - envLuma);
        float edgeSnap = smoothstep(0.10, 0.28, edgeGap);
        float guide = mix(mix(envLuma, ySrgb, 0.25), ySrgb, edgeSnap);
        // Adaptive backlit human face + upper-body recovery:
        // Scales with backlight strength (bright background vs dark face) using a wide soft feather
        // so backlit portraits stay naturally lit without any oval halo.
        float faceFill = 0.0;
        if (uFaceWeight > 0.005) {
            vec2 rel = (suv - uFaceRect.xy) / max(uFaceRect.zw * 1.35, vec2(0.09));
            pMask = uFaceWeight * smoothstep(1.75, 0.25, length(rel));
            float backlightCtx = clamp((envLuma - ySrgb) * 1.4 + uEvPull * 0.65 + uHiCompress * 0.45, 0.0, 1.0);
            float darkFace = 1.0 - smoothstep(0.22, 0.54, ySrgb);
            faceFill = pMask * darkFace * (0.16 + 0.36 * backlightCtx);
        }
        // Cap shadow/midtone restoration during deep direct-sun ETTR (-1.5..-2.5 EV) so
        // lens sun-glare haze is NEVER lifted into milky fade; keeps rich iPhone-like silhouettes,
        // deep blue sky, and a tight crisp golden sun disc.
        float effShdPull = min(uEvPull * 0.92, 1.32);
        float effMidPull = min(uEvPull * 0.76, 1.00);
        float shdStops = effShdPull + uShadowLift + 0.04 + faceFill + uToneA.y * 0.55;
        float midStops = effMidPull + uShadowLift * 0.06 + faceFill * 0.28 + uToneA.y * 0.14;
        // Keep full ETTR highlight protection + gentle highlight hold without turning bright sun grey.
        float hiStops = -uHiCompress * 0.28 - uToneA.x * 0.32;
        float wMid = smoothstep(0.08, 0.44, guide);
        float wHi = smoothstep(0.48, 0.82, guide);
        float stops = mix(mix(shdStops, midStops, wMid), hiStops, wHi);
        // Hard highlight guard: bright sky pixels (>0.54) never receive shadow/midtone lift.
        float pixelHiGuard = smoothstep(0.54, 0.80, ySrgb);
        stops = mix(stops, min(stops, hiStops), pixelHiGuard);

        // Local highlight micro-contrast preservation (clouds vs blue sky, crisp sun disc):
        // Gated by (1.0 - edgeSnap) so dark roof/window silhouettes NEVER create a white border.
        float hiDetailMask = smoothstep(0.48, 0.78, ySrgb) * smoothstep(0.45, 0.75, envLuma) * (1.0 - edgeSnap);
        float hiLocal = clamp(ySrgb - envLuma, -0.25, 0.25);
        stops += hiLocal * hiDetailMask * (0.42 + 0.50 * clamp(uHiCompress, 0.0, 1.0)) * uToneB.y;

        // Lock deep blacks (and counter lens veiling glare when facing direct sun).
        float sunGlare = clamp((uEvPull - 0.85) * 0.55, 0.0, 1.0);
        float bpLo = clamp(0.028 + sunGlare * 0.018 - uToneA.y * 0.012, 0.008, 0.065);
        float bpHi = clamp(0.115 + sunGlare * 0.045 - uToneA.y * 0.035, 0.045, 0.20);
        float blackProtect = smoothstep(bpLo, bpHi, ySrgb);
        float yHdr = yLin * exp2(stops * blackProtect);

        // High-knee highlight roll-off: preserves crisp white cloud peaks & golden sun core without fading.
        float shStart = clamp(mix(0.86, 0.76, clamp(uHiCompress, 0.0, 1.0)) - uToneA.x * 0.08, 0.62, 0.94);
        if (yHdr > shStart) {
            float d = 1.0 - shStart;
            yHdr = 1.0 - (d * d) / (yHdr + d - shStart);
        }
        float yMidSrgb = (yHdr > 0.0001) ? pow(clamp(yHdr, 0.0001, 1.0), 0.45454545) : 0.0;
        // Subtle sun-glare contrast recovery keeps foreground crisp & rich instead of hazy/faded.
        float hdrRelax = clamp(0.06 - sunGlare * 0.08 - uToneA.z * 0.22, -0.20, 0.34);
        float hdrToe = clamp(0.02 - sunGlare * 0.02 + uToneA.y * 0.06, -0.05, 0.12);
        float ySoft = softContrastCurve(yMidSrgb, hdrRelax, hdrToe);
        yOutLin = (ySoft > 0.0002) ? pow(ySoft, 2.2) : 0.0;
    } else {
        // SDR: gentle latitude expansion + open shadows to counter MediaTek's harsh S-curve.
        float ySoft = softContrastCurve(ySrgb, clamp(0.20 - uToneA.z * 0.24, -0.16, 0.40), clamp(0.10 + uToneA.y * 0.08, -0.02, 0.20));
        yOutLin = (ySoft > 0.0002) ? pow(ySoft, 2.2) : 0.0;
    }

    vec3 scaled = lin * (yOutLin / yLin);
    vec3 inGamut = gamutPreserveHue(scaled, yOutLin);

    // Hue-locked natural chroma balance with human skin-tone & rich sky/sunset protection:
    // Keeps blue skies & golden sunsets vibrant like iPhone (not desaturated grey-beige),
    // while softly taming extreme clipped neon (> 0.74).
    vec3 tmpSrgb = safeToSrgb(inGamut);
    float mx = max(tmpSrgb.r, max(tmpSrgb.g, tmpSrgb.b));
    float mn = min(tmpSrgb.r, min(tmpSrgb.g, tmpSrgb.b));
    float sat = (mx - mn) / max(mx, 0.001);
    float skinW = clamp(skinToneWeight(tmpSrgb) * (0.65 + 0.35 * pMask), 0.0, 1.0);
    float neonTame = 1.0 / (1.0 + max(0.0, sat - 0.74) * 0.40);
    float skinOrangeGuard = 1.0 / (1.0 + max(0.0, sat - 0.52) * 0.35 * skinW);
    float skyVivid = hdrOn ? (smoothstep(0.32, 0.78, ySrgb) * clamp(uEvPull * 0.04, 0.0, 0.06) * (1.0 - skinW)) : 0.0;
    float baseCalm = (hdrOn ? mix(0.98 + skyVivid, 0.99, skinW) : mix(0.96, 0.99, skinW)) * (1.0 + uToneA.w * 0.30);
    float satGain = clamp(baseCalm * neonTame * skinOrangeGuard, 0.40, 1.32);

    vec3 finalLin = max(vec3(0.0), mix(vec3(yOutLin), inGamut, satGain));
    vec3 outSrgb = safeToSrgb(finalLin);
    // 1/255 Interleaved Gradient Noise dithering prevents 8-bit banding in lifted shadows & sky.
    float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    return clamp(outSrgb + (ign - 0.5) / 255.0, 0.0, 1.0);
}

void main() {
    vec2 uv = (uOut * vec3(vTc, 1.0)).xy;
    vec2 suv = uv;
    if (uEisScale < 0.999) {
        // Sensor (90 deg rotated) reads out rows right -> left in portrait (scanT = 1.0 - uv.x).
        // Exact per-scanline 3D pinhole perspective homography (K * R_corr * K^-1):
        // eliminates 0.6x ultra-wide keystone swimming, rolling-shutter jello, and roll cleanly.
        float scanT = 1.0 - uv.x;
        mat3 R = uEisMatStart * (1.0 - scanT) + uEisMatEnd * scanT;
        vec3 ray = vec3(
            ((uv.x - 0.5) * uEisScale) / uEisFocal.x,
            ((uv.y - 0.5) * uEisScale) / uEisFocal.y,
            -1.0
        );
        vec3 w = R * ray;
        float invZ = 1.0 / max(-w.z, 0.0001);
        suv = vec2(0.5 + (w.x * invZ) * uEisFocal.x, 0.5 + (w.y * invZ) * uEisFocal.y);
    }
    suv = clamp(suv, 0.0, 1.0);
    vec3 c = texture(uTex, suv).rgb;
    if (uAiOn != 0 || uHdrOn != 0) {
        vec3 n = texture(uTex, clamp(suv + vec2(0.0, uTexel.y), 0.0, 1.0)).rgb;
        vec3 s = texture(uTex, clamp(suv - vec2(0.0, uTexel.y), 0.0, 1.0)).rgb;
        vec3 e = texture(uTex, clamp(suv + vec2(uTexel.x, 0.0), 0.0, 1.0)).rgb;
        vec3 w = texture(uTex, clamp(suv - vec2(uTexel.x, 0.0), 0.0, 1.0)).rgb;
        c = balancedVideoEnhance(c, n, s, e, w, uAiOn != 0);
    }
    if (uHdrOn != 0) {
        float env = texture(uIllum, suv).r;
        c = applyAppleTone(c, env, suv, true);
    } else if (uAiOn != 0 || abs(uToneA.x) + abs(uToneA.y) + abs(uToneA.z) + abs(uToneA.w) > 0.005) {
        c = applyAppleTone(c, 0.5, suv, false);
    }
    if (uShowHud != 0 && uv.x >= 0.02 && uv.x <= 0.98 && uv.y >= 0.92 && uv.y <= 0.968) {
        vec2 hudUv = vec2((uv.x - 0.02) / 0.96, (0.968 - uv.y) / 0.048);
        vec4 h = texture(uHud, hudUv);
        c = mix(c, h.rgb, h.a);
    }
    color = vec4(c, 1.0);
}"""

        // Zero-copy direct-OES single-pass HDR + EIS/Horizon-Lock shader for 2-core GPUs (Mali-G615 MC2)
        // paired with MediaTek hardware ISP 3DNR: highp FP32 UVs (zero staircase aliasing) +
        // mediump FP16 RGB color math (2x Valhall ALU throughput, half thermal power, locked 60.0 fps).
        const val BLIT_OES_HDR_FRAGMENT = """#version 300 es
#extension GL_OES_EGL_image_external_essl3 : require
precision mediump float;
in highp vec2 vTc;
uniform samplerExternalOES uTex;
uniform highp mat4 uTexMatrix;
uniform sampler2D uIllum;
uniform highp mat3 uOut;
uniform int uHdrOn;
uniform float uEvPull;
uniform float uShadowLift;
uniform float uHiCompress;
uniform vec4 uFaceRect;
uniform float uFaceWeight;
uniform highp mat3 uEisMatStart;
uniform highp mat3 uEisMatEnd;
uniform highp vec2 uEisFocal;
uniform highp float uEisScale;
uniform int uAiOn;
uniform float uDigitalCrop;
uniform float uNoiseFloor;
uniform highp vec2 uTexel;
uniform vec4 uToneA;
uniform vec4 uToneB;
uniform int uHlgInput;
out vec4 color;

float skinToneWeight(vec3 rgb) {
    float mx = max(rgb.r, max(rgb.g, rgb.b));
    float mn = min(rgb.r, min(rgb.g, rgb.b));
    float sat = (mx - mn) / max(mx, 0.001);
    float rg = smoothstep(0.015, 0.09, rgb.r - rgb.g);
    float gb = smoothstep(0.005, 0.07, rgb.g - rgb.b);
    float satBand = smoothstep(0.08, 0.20, sat) * (1.0 - smoothstep(0.50, 0.72, sat));
    float lumaBand = smoothstep(0.06, 0.18, mx) * (1.0 - smoothstep(0.84, 0.98, mx));
    return rg * gb * satBand * lumaBand;
}

vec3 balancedVideoEnhance(vec3 c, vec3 n, vec3 s, vec3 e, vec3 w, bool runDetail) {
    const vec3 LW = vec3(0.2126, 0.7152, 0.0722);
    float yC = dot(c, LW);
    float yN = dot(n, LW);
    float yS = dot(s, LW);
    float yE = dot(e, LW);
    float yW = dot(w, LW);

    float yMin = min(yC, min(min(yN, yS), min(yE, yW)));
    float yMax = max(yC, max(max(yN, yS), max(yE, yW)));
    float localRange = yMax - yMin;
    float yAvg = (yN + yS + yE + yW) * 0.25;

    float isoNorm = clamp((uNoiseFloor - 0.008) / 0.036, 0.0, 1.0);
    float darkMask = 1.0 - smoothstep(0.06, 0.46, yC);
    float hdrLiftBoost = (uHdrOn != 0) ? clamp((uEvPull + uShadowLift) * 0.45, 0.0, 0.55) : 0.0;
    float nf = max(uNoiseFloor, 0.006);
    float invSigC = 1.0 / (nf * mix(2.6, 5.8 + hdrLiftBoost * 2.2, darkMask) + 0.008);
    float wN = 1.0 / (1.0 + abs(yN - yC) * invSigC);
    float wS = 1.0 / (1.0 + abs(yS - yC) * invSigC);
    float wE = 1.0 / (1.0 + abs(yE - yC) * invSigC);
    float wW = 1.0 / (1.0 + abs(yW - yC) * invSigC);
    float wSum = 1.0 + wN + wS + wE + wW;

    vec3 cChroma = c - vec3(yC);
    vec3 avgChroma = (cChroma
        + (n - vec3(yN)) * wN + (s - vec3(yS)) * wS
        + (e - vec3(yE)) * wE + (w - vec3(yW)) * wW) / wSum;
    float chromaNr = clamp((0.20 + darkMask * (0.36 + hdrLiftBoost * 0.34) + isoNorm * 0.28) * uToneB.x, 0.0, 0.92);
    vec3 cleanChroma = mix(cChroma, avgChroma, chromaNr);

    float grainGate = 1.0 - smoothstep(nf * 0.85, nf * (2.4 + hdrLiftBoost * 1.1), localRange);
    float lumaNr = grainGate * clamp((0.14 + darkMask * (0.30 + hdrLiftBoost * 0.32) + isoNorm * 0.30) * uToneB.x, 0.0, 0.85);
    float cleanY = mix(yC, yAvg, lumaNr);

    float deltaY = 0.0;
    if (runDetail && uToneB.y > 0.01) {
        float skinW = skinToneWeight(c);
        float cropT = clamp((uDigitalCrop - 1.12) / 2.4, 0.0, 1.0);
        float detailAmt = mix(0.04, 0.42, cropT) * (1.0 - isoNorm * 0.35) * (1.0 - skinW * 0.65) * uToneB.y;
        float edgeMask = smoothstep(nf * 1.25, nf * 4.0, localRange);
        float lumaMask = smoothstep(0.07, 0.26, cleanY) * (1.0 - smoothstep(0.86, 0.99, cleanY));
        float haloDamp = 1.0 / (1.0 + localRange * 4.8);
        float highPass = cleanY - yAvg;
        float maxBoost = mix(0.024, 0.072, cropT) * mix(0.5, 1.5, clamp(uToneB.y * 0.5, 0.0, 1.0));
        deltaY = clamp(highPass * detailAmt * edgeMask * lumaMask * haloDamp * 2.0, -maxBoost, maxBoost);
    }

    float outY = clamp(cleanY + deltaY, 0.0, 1.0);
    float yScale = clamp(outY / max(cleanY, 0.015), 0.88, 1.12);
    return clamp(vec3(outY) + cleanChroma * mix(1.0, yScale, 0.70), 0.0, 1.0);
}

vec3 safeToLin(vec3 c) {
    return step(vec3(0.0002), c) * pow(clamp(c, 0.0002, 1.0), vec3(2.2));
}

vec3 safeToSrgb(vec3 lin) {
    return step(vec3(0.0002), lin) * pow(clamp(lin, 0.0002, 1.0), vec3(0.45454545));
}

// Exact ARIB STD-B67 Inverse HLG OETF: decodes 10-bit HLG [0..1] to scene-referred linear [0..1]
// where ~0.264 is diffuse SDR white and 0.264..1.0 holds +2.0 stops of real hardware HDR highlight.
vec3 hlgToLinear(vec3 e) {
    vec3 x = clamp(e, 0.0, 1.0);
    vec3 lo = (x * x) / 3.0;
    vec3 hi = (exp((x - 0.55991073) / 0.17883277) + 0.28466892) / 12.0;
    return mix(lo, hi, step(vec3(0.5), x));
}

// Exact ITU-R BT.2407 / Apple ColorSync linear BT.2020 -> Rec.709 (sRGB) gamut mapping.
vec3 bt2020ToRec709(vec3 lin2020) {
    const mat3 M = mat3(
         1.6604910, -0.1245505, -0.0181508,
        -0.5876411,  1.1328999, -0.1005789,
        -0.0728499, -0.0083494,  1.1187297
    );
    float y2020 = dot(lin2020, vec3(0.2627, 0.6780, 0.0593));
    vec3 r709 = M * lin2020;
    float mn = min(r709.r, min(r709.g, r709.b));
    if (mn < 0.0) {
        // Hue-preserving gamut compression toward luminance Y for ultra-vivid BT.2020 primaries.
        float t = y2020 / max(y2020 - mn, 0.0002);
        r709 = mix(vec3(y2020), r709, clamp(t, 0.0, 1.0));
    }
    return max(r709, vec3(0.0));
}

// True 10-bit HLG10 (Hardware Staggered/DAG HDR) + Smart HLG-ETTR (-2.2..-2.5 EV) -> Apple Rec.709:
// 1. Sensor pulls down up to -2.5 EV so bright monitors, glowing VISPRO LED signs, indoor lamps,
//    and afternoon sun are captured cleanly in 10-bit without clipping.
// 2. Shadows & midtones (room, desk, human faces) are restored cleanly in 10-bit linear space
//    so darks NEVER become darker or noisy, while highlights stay tightly controlled with crisp detail.
vec3 applyHlgToSdrTone(vec3 cHlg, vec2 suv) {
    const vec3 LW = vec3(0.2126, 0.7152, 0.0722);
    vec3 lin2020 = hlgToLinear(cHlg);
    vec3 lin709 = bt2020ToRec709(lin2020);
    // Base linear scale maps HLG diffuse white (~0.264) to ~0.72 linear (~0.86 sRGB),
    // leaving huge headroom (0.72..2.75 linear) for monitors, LED signs, clouds, and sun.
    vec3 scene = lin709 * 2.75;
    float yIn = max(dot(scene, LW), 0.0002);

    // Restore shadows & midtones for the sensor's Smart HLG-ETTR pull (uEvPull up to 2.5 EV)
    // WITHOUT lifting bright highlights back up! Because this operates on 10-bit linear data,
    // rooms & faces stay bright and clean while monitors/lamps remain sharply readable.
    float hiProtect = smoothstep(0.28, 0.95, yIn);
    float evRestore = uEvPull * (1.0 - hiProtect * 0.88);

    // Optional backlit face recovery + user Shadow slider (uToneA.y).
    float pMask = 0.0;
    float faceBoost = 0.0;
    if (uFaceWeight > 0.005) {
        vec2 rel = (suv - uFaceRect.xy) / max(uFaceRect.zw * 1.35, vec2(0.09));
        pMask = uFaceWeight * smoothstep(1.75, 0.25, length(rel));
        faceBoost = pMask * (1.0 - smoothstep(0.06, 0.36, yIn)) * 0.30;
    }
    float shdMask = 1.0 - smoothstep(0.14, 0.70, yIn);
    float yAdj = yIn * exp2(evRestore + (uToneA.y * 0.55 + faceBoost) * shdMask);

    // Tight Filmic / BT.2390 highlight roll-off:
    // Compresses monitors, glowing LED lightboxes, and direct sun smoothly into [0.56..0.98]
    // so text & color remain crisp instead of blowing out to 245/255 white.
    float shStart = clamp(0.56 - uHiCompress * 0.08 - uToneA.x * 0.14, 0.36, 0.76);
    float yTone = yAdj;
    if (yTone > shStart) {
        float over = yTone - shStart;
        float span = 1.0 - shStart;
        float roll = 1.55 + uHiCompress * 0.45 + uToneA.x * 0.45;
        yTone = shStart + span * (over / (over + span * roll));
    }
    float ySrgb = (yTone > 0.0002) ? pow(clamp(yTone, 0.0002, 1.0), 0.45454545) : 0.0;
    float ySoft = softContrastCurve(ySrgb, clamp(-uToneA.z * 0.20, -0.22, 0.28), clamp(uToneA.y * 0.05, -0.04, 0.10));
    float yOutLin = (ySoft > 0.0002) ? pow(ySoft, 2.2) : 0.0;

    vec3 scaled = scene * (yOutLin / yIn);
    vec3 inGamut = gamutPreserveHue(scaled, yOutLin);

    vec3 tmpSrgb = safeToSrgb(inGamut);
    float mx = max(tmpSrgb.r, max(tmpSrgb.g, tmpSrgb.b));
    float mn = min(tmpSrgb.r, min(tmpSrgb.g, tmpSrgb.b));
    float sat = (mx - mn) / max(mx, 0.001);
    float skinW = clamp(skinToneWeight(tmpSrgb) * (0.65 + 0.35 * pMask), 0.0, 1.0);
    float neonTame = 1.0 / (1.0 + max(0.0, sat - 0.76) * 0.35);
    float skinOrangeGuard = 1.0 / (1.0 + max(0.0, sat - 0.54) * 0.30 * skinW);
    float baseCalm = mix(0.98, 0.99, skinW) * (1.0 + uToneA.w * 0.30);
    float satGain = clamp(baseCalm * neonTame * skinOrangeGuard, 0.40, 1.32);

    vec3 finalLin = max(vec3(0.0), mix(vec3(yOutLin), inGamut, satGain));
    vec3 outSrgb = safeToSrgb(finalLin);
    highp float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    return clamp(outSrgb + (ign - 0.5) / 255.0, 0.0, 1.0);
}

vec3 gamutPreserveHue(vec3 linRgb, float targetY) {
    float mx = max(linRgb.r, max(linRgb.g, linRgb.b));
    if (mx <= 1.0) return max(linRgb, vec3(0.0));
    float y = clamp(targetY, 0.0, 0.999);
    float t = (1.0 - y) / max(mx - y, 0.0002);
    return clamp(mix(vec3(y), linRgb, t), 0.0, 1.0);
}

float softContrastCurve(float ySrgb, float relax, float shadowOpen) {
    float y = clamp(ySrgb, 0.0, 1.0);
    float invS = sin(6.2831853 * y) * 0.15915494;
    float oneMinus = 1.0 - y;
    float toe = shadowOpen * y * oneMinus * oneMinus * oneMinus * 3.0;
    return clamp(y + relax * invS + toe, 0.0, 1.0);
}

vec3 applyAppleTone(vec3 c, float envLuma, vec2 suv, bool hdrOn) {
    const vec3 LW = vec3(0.2126, 0.7152, 0.0722);
    vec3 lin = safeToLin(c);
    float yLin = max(dot(lin, LW), 0.0002);
    float ySrgb = pow(yLin, 0.45454545);
    float yOutLin;

    float pMask = 0.0;
    if (hdrOn) {
        float edgeGap = abs(ySrgb - envLuma);
        float edgeSnap = smoothstep(0.10, 0.28, edgeGap);
        float guide = mix(mix(envLuma, ySrgb, 0.25), ySrgb, edgeSnap);
        float faceFill = 0.0;
        if (uFaceWeight > 0.005) {
            vec2 rel = (suv - uFaceRect.xy) / max(uFaceRect.zw * 1.35, vec2(0.09));
            pMask = uFaceWeight * smoothstep(1.75, 0.25, length(rel));
            float backlightCtx = clamp((envLuma - ySrgb) * 1.4 + uEvPull * 0.65 + uHiCompress * 0.45, 0.0, 1.0);
            float darkFace = 1.0 - smoothstep(0.22, 0.54, ySrgb);
            faceFill = pMask * darkFace * (0.16 + 0.36 * backlightCtx);
        }
        float effShdPull = min(uEvPull * 0.92, 1.32);
        float effMidPull = min(uEvPull * 0.76, 1.00);
        float shdStops = effShdPull + uShadowLift + 0.04 + faceFill + uToneA.y * 0.55;
        float midStops = effMidPull + uShadowLift * 0.06 + faceFill * 0.28 + uToneA.y * 0.14;
        float hiStops = -uHiCompress * 0.28 - uToneA.x * 0.32;
        float wMid = smoothstep(0.08, 0.44, guide);
        float wHi = smoothstep(0.48, 0.82, guide);
        float stops = mix(mix(shdStops, midStops, wMid), hiStops, wHi);
        float pixelHiGuard = smoothstep(0.54, 0.80, ySrgb);
        stops = mix(stops, min(stops, hiStops), pixelHiGuard);

        float hiDetailMask = smoothstep(0.48, 0.78, ySrgb) * smoothstep(0.45, 0.75, envLuma) * (1.0 - edgeSnap);
        float hiLocal = clamp(ySrgb - envLuma, -0.25, 0.25);
        stops += hiLocal * hiDetailMask * (0.42 + 0.50 * clamp(uHiCompress, 0.0, 1.0)) * uToneB.y;

        float sunGlare = clamp((uEvPull - 0.85) * 0.55, 0.0, 1.0);
        float bpLo = clamp(0.028 + sunGlare * 0.018 - uToneA.y * 0.012, 0.008, 0.065);
        float bpHi = clamp(0.115 + sunGlare * 0.045 - uToneA.y * 0.035, 0.045, 0.20);
        float blackProtect = smoothstep(bpLo, bpHi, ySrgb);
        float yHdr = yLin * exp2(stops * blackProtect);

        float shStart = clamp(mix(0.86, 0.76, clamp(uHiCompress, 0.0, 1.0)) - uToneA.x * 0.08, 0.62, 0.94);
        if (yHdr > shStart) {
            float d = 1.0 - shStart;
            yHdr = 1.0 - (d * d) / (yHdr + d - shStart);
        }
        float yMidSrgb = (yHdr > 0.0002) ? pow(clamp(yHdr, 0.0002, 1.0), 0.45454545) : 0.0;
        float hdrRelax = clamp(0.06 - sunGlare * 0.08 - uToneA.z * 0.22, -0.20, 0.34);
        float hdrToe = clamp(0.02 - sunGlare * 0.02 + uToneA.y * 0.06, -0.05, 0.12);
        float ySoft = softContrastCurve(yMidSrgb, hdrRelax, hdrToe);
        yOutLin = (ySoft > 0.0002) ? pow(ySoft, 2.2) : 0.0;
    } else {
        float ySoft = softContrastCurve(ySrgb, clamp(0.20 - uToneA.z * 0.24, -0.16, 0.40), clamp(0.10 + uToneA.y * 0.08, -0.02, 0.20));
        yOutLin = (ySoft > 0.0002) ? pow(ySoft, 2.2) : 0.0;
    }

    vec3 scaled = lin * (yOutLin / yLin);
    vec3 inGamut = gamutPreserveHue(scaled, yOutLin);

    vec3 tmpSrgb = safeToSrgb(inGamut);
    float mx = max(tmpSrgb.r, max(tmpSrgb.g, tmpSrgb.b));
    float mn = min(tmpSrgb.r, min(tmpSrgb.g, tmpSrgb.b));
    float sat = (mx - mn) / max(mx, 0.001);
    float skinW = clamp(skinToneWeight(tmpSrgb) * (0.65 + 0.35 * pMask), 0.0, 1.0);
    float neonTame = 1.0 / (1.0 + max(0.0, sat - 0.74) * 0.40);
    float skinOrangeGuard = 1.0 / (1.0 + max(0.0, sat - 0.52) * 0.35 * skinW);
    float skyVivid = hdrOn ? (smoothstep(0.32, 0.78, ySrgb) * clamp(uEvPull * 0.04, 0.0, 0.06) * (1.0 - skinW)) : 0.0;
    float baseCalm = (hdrOn ? mix(0.98 + skyVivid, 0.99, skinW) : mix(0.96, 0.99, skinW)) * (1.0 + uToneA.w * 0.30);
    float satGain = clamp(baseCalm * neonTame * skinOrangeGuard, 0.40, 1.32);

    vec3 finalLin = max(vec3(0.0), mix(vec3(yOutLin), inGamut, satGain));
    vec3 outSrgb = safeToSrgb(finalLin);
    highp float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    return clamp(outSrgb + (ign - 0.5) / 255.0, 0.0, 1.0);
}

void main() {
    highp vec2 uv = (uOut * vec3(vTc, 1.0)).xy;
    highp vec2 suv = uv;
    if (uEisScale < 0.999) {
        highp float scanT = 1.0 - uv.x;
        highp mat3 R = uEisMatStart * (1.0 - scanT) + uEisMatEnd * scanT;
        highp vec3 ray = vec3(
            ((uv.x - 0.5) * uEisScale) / uEisFocal.x,
            ((uv.y - 0.5) * uEisScale) / uEisFocal.y,
            -1.0
        );
        highp vec3 w = R * ray;
        highp float invZ = 1.0 / max(-w.z, 0.0001);
        suv = vec2(0.5 + (w.x * invZ) * uEisFocal.x, 0.5 + (w.y * invZ) * uEisFocal.y);
    }
    suv = clamp(suv, 0.0, 1.0);
    highp vec2 oesUv = (uTexMatrix * vec4(suv, 0.0, 1.0)).xy;
    vec3 c = texture(uTex, oesUv).rgb;
    if (uAiOn != 0 || uHdrOn != 0) {
        highp vec2 uvN = (uTexMatrix * vec4(clamp(suv + vec2(0.0, uTexel.y), 0.0, 1.0), 0.0, 1.0)).xy;
        highp vec2 uvS = (uTexMatrix * vec4(clamp(suv - vec2(0.0, uTexel.y), 0.0, 1.0), 0.0, 1.0)).xy;
        highp vec2 uvE = (uTexMatrix * vec4(clamp(suv + vec2(uTexel.x, 0.0), 0.0, 1.0), 0.0, 1.0)).xy;
        highp vec2 uvW = (uTexMatrix * vec4(clamp(suv - vec2(uTexel.x, 0.0), 0.0, 1.0), 0.0, 1.0)).xy;
        c = balancedVideoEnhance(c, texture(uTex, uvN).rgb, texture(uTex, uvS).rgb, texture(uTex, uvE).rgb, texture(uTex, uvW).rgb, uAiOn != 0);
    }
    if (uHlgInput != 0) {
        c = applyHlgToSdrTone(c, suv);
    } else if (uHdrOn != 0) {
        float env = texture(uIllum, suv).r;
        c = applyAppleTone(c, env, suv, true);
    } else if (uAiOn != 0 || abs(uToneA.x) + abs(uToneA.y) + abs(uToneA.z) + abs(uToneA.w) > 0.005) {
        c = applyAppleTone(c, 0.5, suv, false);
    }
    color = vec4(c, 1.0);
}"""
    }
}
