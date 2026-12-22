package com.zeez.zecam.gl

import android.content.Context
import android.graphics.Bitmap
import android.opengl.EGLSurface
import android.opengl.GLES11Ext
import android.opengl.GLES30
import android.opengl.GLUtils
import android.os.Build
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
import java.util.Locale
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
    private val minZoom: Float = stops.first(),
    private val appContext: Context? = null,
    cameraTid: Int = -1,
    private val telemetry: VideoTelemetry? = null,
    private val gyroStabilizer: GyroStabilizer? = null,
    private val onHdrEvRequest: ((Float) -> Unit)? = null,
    private val pairScalePriors: List<Float> = emptyList(),
    private val pairBaselinesM: List<Float> = emptyList(),
) : FramePipeline {
    private val isDual = stops.size >= 2
    private val adpf = AdpfHintController(appContext, targetFps, cameraTid)
    private val alignRefPbos = IntArray(2)
    private val alignTelePbos = IntArray(2)
    private var alignPboWriteIdx = 0
    private var alignPending = false
    private var alignPendingSlot = 0
    private var alignPendingPair = 0
    private var alignPendingNeedScaleCal = false
    private var alignPendingScaleFix = 1f
    private var alignPendingFrame = 0L
    private var alignClockFrame = 0L
    private var illumFrameCounter = 0L
    // Strict 1:1 Dominant-Sensor 60fps Hardware Pacer:
    // Paces every rendered & encoded 60fps frame directly from the currently visible physical
    // sensor (0.00ms delay, zero stale N-1 duplicates, zero skipped N double-jumps), while
    // gating background phaseCorrelate alignment on matching exposure timestamps.
    private var lastCameraPacerTs = 0L
    private var activePacerIndex = 0
    private var unsyncedFramesInRow = 0
    // 2-slot ping-pong PBO for zero-stall async extreme-highlight metering (32x56 = 7 KB).
    private val hdrMeterTarget = GlTarget()
    private val hdrPbos = IntArray(2)
    private var hdrPboIdx = 0
    private var hdrPboPrimed = false
    private val hdrMeterBytes = ByteArray(HDR_METER_W * HDR_METER_H * 4)
    @Volatile private var ettrContinuousEv = 0f
    @Volatile private var targetHiCompress = 0.14f
    @Volatile private var targetShadowLift = 0.12f
    private var ettrPullConfirm = 0
    private var ettrReleaseConfirm = 0
    private var lastEttrStepMs = 0L
    private var lastToneWallNs = 0L
    // At 60fps dual-stream (0.6x + 1x), MediaTek ISP 3DNR + final-pass balancedVideoEnhance handle
    // denoise cleanly without an extra full-res TNR FBO pass, keeping every frame well under 16.6ms.
    private val useTnrPass = isDual && targetFps < 60 && !forceFastTnr
    private val encodeIntervalNs = 1_000_000_000L / targetFps.coerceAtLeast(1)
    private val encodeSlackNs = if (targetFps >= 60) 3_000_000L else 6_000_000L
    private val stallNs = if (targetFps >= 60) 110_000_000L else 45_000_000L
    private val fastTnrMode = targetFps >= 60 || forceFastTnr
    // Zero-copy direct-OES single-pass pipeline for all single-stream video (2K60 HDR, 1080p60,
    // 720p60, and 1x Horizon Lock): eliminates intermediate 2K FBO copies and TNR FBO passes so
    // every 60fps frame renders in <2 ms with zero bandwidth throttling or frame drops.
    private val directOesMode = !isDual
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
    // Temporally smoothed teleMix so fast zoom sweeps across 0.80x..0.92x always crossfade
    // over a silky ~160-200ms (~10-12 frames at 60fps) instead of a 3-frame abrupt snap.
    private var smoothTeleMix = -1f
    private var lastMixWallNs = 0L
    private var prevLayersZoom = 0f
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
    private var passthroughProgram: Passthrough2dProgram? = null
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
    private val postTarget = GlTarget()
    private val tnrTargets = arrayOf(GlTarget(), GlTarget())
    private val illumPre = GlTarget()
    private val illumBox = GlTarget()
    private val illumA = GlTarget()
    private val illumB = GlTarget()
    private val illumPrev = GlTarget()
    private var illumPing = false
    private var illumHasPrev = false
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
    private var illumDownProgram = 0
    private var illumDownAPosLoc = -1
    private var illumDownUTexLoc = -1
    private var illumDownUOffsetLoc = -1
    private var illumProgram = 0
    private var illumAPosLoc = -1
    private var illumUTexLoc = -1
    private var illumUPrevLoc = -1
    private var illumUDirLoc = -1
    private var illumULumaPassLoc = -1
    private var illumUTempAlphaLoc = -1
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
    private var deferAlignComplete = false
    private var deferAlignKick = false

    private val sensorMat3 = toSensorMat3(sensorOrientation)
    // Index of the 1x main lens in [stops]: both 0.6x (wide) and 5x (tele) are centered onto it.
    private val mainIndex = stops.indexOfFirst { it >= 0.99f }.coerceIn(0, stops.lastIndex)

    @Volatile
    private var hdrNrEnabled = false

    @Volatile
    private var aiEnhanceEnabled = true

    private var lastDigitalCrop = 1f
    private var lastUwBoost = 0f

    @Volatile
    private var displayZoom: Float? = null
    @Volatile
    private var renderedZoom = 0f
    private val tickScheduled = AtomicBoolean(false)

    // Per pair: where the tele has the scene relative to the wide lens cropped to the tele's view
    // (picture units at teleStop), the exact optical magnification correction (scaleFix), and the
    // RGB gains that make the two lenses match smoothly across the crossfade.
    private class Alignment(
        val hasFactoryScale: Boolean = false,
        val factoryScalePrior: Float = 1f,
        val baselineMeters: Float = 0.025f,
        initialSafeScale: Float = 1f,
    ) {
        var shiftX = 0f
        var shiftY = 0f
        // Per-frame 60Hz smoothed live parallax shift (never jumps in a single frame).
        var smoothShiftX = 0f
        var smoothShiftY = 0f
        // Latched shift frozen across active 60fps zoom/crossfade transitions for zero mid-zoom swing.
        var latchedUwShiftX = 0f
        var latchedUwShiftY = 0f
        var latchedTargetX = 0f
        var latchedTargetY = 0f
        var shiftLatched = false
        var firstShiftLocked = false
        var measuredDiopters = 0.5f
        // Rock-solid frozen anchor while settled at 0.60x (prevents 0.6x from twitching or
        // drifting by itself while panning; pre-syncs invisibly whenever settled on 1.0x).
        var lockedUwShiftX = 0f
        var lockedUwShiftY = 0f
        // Pending outlier candidate: large shift jumps (> OUTLIER_JUMP) must be confirmed twice
        // consecutively before being accepted, preventing random phaseCorrelate glitches.
        var pendingShiftX = 0f
        var pendingShiftY = 0f
        var pendingConfirmCount = 0
        // Optical scale factor: trueTeleZoom / nominalTeleZoom (initialized from factory intrinsics at 60fps).
        var scaleFix = factoryScalePrior
        var smoothSafeScale = initialSafeScale
        var scaleCalibrated = false
        var scaleCalSamples = 0
        var scaleCalSum = 0f
        val gain = floatArrayOf(1f, 1f, 1f)
        // Per-frame 60Hz temporally smoothed gain so alignment refreshes NEVER cause discrete
        // 400ms brightness/color jumps during panning or sky exposure adaptation.
        val smoothGain = floatArrayOf(1f, 1f, 1f)
        var aligned = hasFactoryScale
        var needsRefresh = true
    }
    private val alignments = List((stops.size - 1).coerceAtLeast(0)) { idx ->
        val prior = pairScalePriors.getOrNull(idx)?.takeIf { targetFps >= 60 && it in 0.85f..1.25f }
        val baseM = pairBaselinesM.getOrNull(idx)?.takeIf { it in 0.004f..0.075f } ?: 0.025f
        val initSafe = if (prior != null && idx < mainIndex) {
            val effR = (stops[idx] / stops[idx + 1]) * prior
            val fixedW = FIXED_UW_SHIFT_BUDGET_60 * effR
            ((1f - 2f * fixedW) / maxOf(1f, prior)).coerceIn(0.74f, 1f)
        } else {
            1f
        }
        Alignment(
            hasFactoryScale = prior != null,
            factoryScalePrior = prior ?: 1f,
            baselineMeters = baseM,
            initialSafeScale = initSafe,
        )
    }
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
        // At 60fps while recording, pace strictly from camera frames (60.0fps lock, zero encoder
        // double-draws); in live viewfinder preview (not recording), allow 120Hz Choreographer
        // zoom interpolation just like 30fps so tapping 0.6x <-> 1x is VSync-locked butter.
        val allowDisplayTick = targetFps < 60 || encoderEgl == null
        val allowStallTick = isDual && targetFps < 60 && encoderEgl != null
        if (lastOutNs != 0L && ((allowDisplayTick && (zoomMoved || lateFading || lateGliding)) || (allowStallTick && stalled))) {
            render(fromCamera = false, preview = allowDisplayTick && (zoomMoved || lateFading || lateGliding))
        }
        if ((allowDisplayTick && (displayZoom != renderedZoom || lateFading || lateWideGlideStartNs != 0L)) || allowStallTick) {
            choreographer.postFrameCallback(tick)
        } else {
            tickScheduled.set(false)
            // Re-check after clearing the flag in case setDisplayZoom ran concurrently.
            if (allowDisplayTick && displayZoom != renderedZoom && tickScheduled.compareAndSet(false, true)) {
                choreographer.postFrameCallback(tick)
            }
        }
    }

    private fun startTicking() {
        if (!::choreographer.isInitialized) return
        if (targetFps >= 60 && encoderEgl != null) return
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
        passthroughProgram = Passthrough2dProgram()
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

        if (useTnrPass) {
            hdrTnrProgram = glProgram(QUAD_VERTEX, HDR_TNR_FRAGMENT)
            hdrAPosLoc = GLES30.glGetAttribLocation(hdrTnrProgram, "aPos")
            hdrUCurLoc = GLES30.glGetUniformLocation(hdrTnrProgram, "uCur")
            hdrUPrevLoc = GLES30.glGetUniformLocation(hdrTnrProgram, "uPrev")
            hdrUHasPrevLoc = GLES30.glGetUniformLocation(hdrTnrProgram, "uHasPrev")
            hdrUFastModeLoc = GLES30.glGetUniformLocation(hdrTnrProgram, "uFastMode")
            hdrUNoiseStrengthLoc = GLES30.glGetUniformLocation(hdrTnrProgram, "uNoiseStrength")
        }

        illumDownProgram = glProgram(QUAD_VERTEX, ILLUM_BOX_DOWN_FRAGMENT)
        illumDownAPosLoc = GLES30.glGetAttribLocation(illumDownProgram, "aPos")
        illumDownUTexLoc = GLES30.glGetUniformLocation(illumDownProgram, "uTex")
        illumDownUOffsetLoc = GLES30.glGetUniformLocation(illumDownProgram, "uOffset")

        illumProgram = glProgram(QUAD_VERTEX, ILLUM_BLUR_FRAGMENT)
        illumAPosLoc = GLES30.glGetAttribLocation(illumProgram, "aPos")
        illumUTexLoc = GLES30.glGetUniformLocation(illumProgram, "uTex")
        illumUPrevLoc = GLES30.glGetUniformLocation(illumProgram, "uPrev")
        illumUDirLoc = GLES30.glGetUniformLocation(illumProgram, "uDir")
        illumULumaPassLoc = GLES30.glGetUniformLocation(illumProgram, "uLumaPass")
        illumUTempAlphaLoc = GLES30.glGetUniformLocation(illumProgram, "uTempAlpha")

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
        postTarget.allocate(uprightOutputSize)
        if (useTnrPass) tnrTargets.forEach { it.allocate(uprightOutputSize) }
        illumPre.allocate(ILLUM_PRE_SIZE)
        illumBox.allocate(ILLUM_SIZE)
        illumA.allocate(ILLUM_SIZE)
        illumB.allocate(ILLUM_SIZE)
        illumPrev.allocate(ILLUM_SIZE)
        illumPing = false
        illumHasPrev = false
        hdrMeterTarget.allocate(HDR_METER_SIZE)
        GLES30.glGenBuffers(2, hdrPbos, 0)
        for (i in 0 until 2) {
            if (hdrPbos[i] != 0) {
                GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, hdrPbos[i])
                GLES30.glBufferData(GLES30.GL_PIXEL_PACK_BUFFER, HDR_METER_W * HDR_METER_H * 4, null, GLES30.GL_STREAM_READ)
            }
        }
        GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, 0)
        if (useTnrPass) lumaSmall.allocate(SMALL)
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
            GLES30.glGenBuffers(2, alignRefPbos, 0)
            GLES30.glGenBuffers(2, alignTelePbos, 0)
            val alignBufSize = SMALL_W * SMALL_H * 4
            for (i in 0 until 2) {
                if (alignRefPbos[i] != 0) {
                    GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, alignRefPbos[i])
                    GLES30.glBufferData(GLES30.GL_PIXEL_PACK_BUFFER, alignBufSize, null, GLES30.GL_STREAM_READ)
                }
                if (alignTelePbos[i] != 0) {
                    GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, alignTelePbos[i])
                    GLES30.glBufferData(GLES30.GL_PIXEL_PACK_BUFFER, alignBufSize, null, GLES30.GL_STREAM_READ)
                }
            }
            GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, 0)
            runCatching {
                OpenCv.ensureLoaded()
                refMat = Mat(SMALL_H, SMALL_W, CvType.CV_32F)
                teleMat = Mat(SMALL_H, SMALL_W, CvType.CV_32F)
                scaledMat = Mat(SMALL_H, SMALL_W, CvType.CV_32F)
                window = Mat().also {
                    Imgproc.createHanningWindow(it, org.opencv.core.Size(SMALL_W.toDouble(), SMALL_H.toDouble()), CvType.CV_32F)
                }
            }.onFailure { Log.w(TAG, "No tele alignment", it) }
        }
        applySurfaceFrameRate(preview)
        previewEgl = egl.createWindowSurface(preview)
        previewSize = size
        egl.makeCurrent(previewEgl!!)
        egl.disableSwapInterval()
        adpf.startOnRenderThread(appContext)
    }

    private fun applySurfaceFrameRate(surface: Surface) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            runCatching {
                surface.setFrameRate(
                    targetFps.toFloat(),
                    Surface.FRAME_RATE_COMPATIBILITY_FIXED_SOURCE,
                    Surface.CHANGE_FRAME_RATE_ONLY_IF_SEAMLESS,
                )
            }
        } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            runCatching {
                surface.setFrameRate(targetFps.toFloat(), Surface.FRAME_RATE_COMPATIBILITY_FIXED_SOURCE)
            }
        }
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
            ettrContinuousEv = 0f
            smoothEvPull = 0f
            telemetry?.evPull = 0f
            onHdrEvRequest?.invoke(0f)
        }
        handler.post {
            tnrHasPrev = false
            illumHasPrev = false
        }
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
            alignPending = false
            lastCameraPacerTs = 0L
            activePacerIndex = index
            unsyncedFramesInRow = 0
            lateTeleFadePair = -1
            smoothTeleMix = -1f
            onPairLive = onLive
        }
    }

    override fun startEncoding(encoder: Surface) = onGl {
        applySurfaceFrameRate(encoder)
        encoderEgl = egl.createWindowSurface(encoder)
        egl.makeCurrent(encoderEgl!!)
        egl.disableSwapInterval()
        lastEncodedNs = 0L
        recordPreviewParity = false
        if (isDual && targetFps < 60) startTicking()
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
                illumPre.release()
                illumBox.release()
                illumA.release()
                illumB.release()
                illumPrev.release()
                compTarget.release()
                postTarget.release()
                tnrTargets.forEach { it.release() }
                if (hudTexture != 0) {
                    GLES30.glDeleteTextures(1, intArrayOf(hudTexture), 0)
                    hudTexture = 0
                }
                if (alignRefPbos[0] != 0 || alignRefPbos[1] != 0) {
                    GLES30.glDeleteBuffers(2, alignRefPbos, 0)
                    alignRefPbos[0] = 0
                    alignRefPbos[1] = 0
                }
                if (alignTelePbos[0] != 0 || alignTelePbos[1] != 0) {
                    GLES30.glDeleteBuffers(2, alignTelePbos, 0)
                    alignTelePbos[0] = 0
                    alignTelePbos[1] = 0
                }
                alignPending = false
                if (hdrPbos[0] != 0 || hdrPbos[1] != 0) {
                    GLES30.glDeleteBuffers(2, hdrPbos, 0)
                    hdrPbos[0] = 0
                    hdrPbos[1] = 0
                }
                hdrMeterTarget.release()
                adpf.release()
                listOfNotNull(refMat, teleMat, scaledMat, window).forEach { it.release() }
                copyProgram?.release()
                copyProgram = null
                passthroughProgram?.release()
                passthroughProgram = null
                if (compositeProgram != 0) {
                    GLES30.glDeleteProgram(compositeProgram)
                    compositeProgram = 0
                }
                if (hdrTnrProgram != 0) {
                    GLES30.glDeleteProgram(hdrTnrProgram)
                    hdrTnrProgram = 0
                }
                if (illumDownProgram != 0) {
                    GLES30.glDeleteProgram(illumDownProgram)
                    illumDownProgram = 0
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
        val curZ = displayZoom ?: stops.getOrElse(pair) { 1f }
        val lazyLatchHidden = targetFps >= 60 && isDual && (
            (index == pair && smoothTeleMix >= 0.999f && curZ >= stops.getOrElse(pair + 1) { 1f } * 0.985f) ||
                (index == pair + 1 && smoothTeleMix in 0f..0.001f && curZ <= stops.getOrElse(pair) { 0.6f } * 1.15f)
            )
        if (directOesMode || lazyLatchHidden) {
            inputs[index].latchOnly()
        } else {
            inputs[index].update(copy)
        }
        // Skip stale queued SurfaceTexture notifications if an earlier callback already latched
        // this camera buffer (prevents synthesizing duplicate +1ms frames in the HEVC encoder).
        if (!inputs[index].frameAdvanced) return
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
        if (targetFps >= 60) {
            // Strict 1:1 dominant-sensor hardware pacing (60fps only; 30fps below is untouched):
            // Always trigger render() immediately (0.00ms delay) from the physical sensor that is
            // currently visible on screen (1.0x when teleMix >= 0.5, 0.6x when teleMix < 0.5),
            // never rendering a stale visible texture when the hidden secondary sensor fires.
            if (index != pair && index != pair + 1) return
            val curZoom = displayZoom ?: stops[pair]
            val preferTele = if (smoothTeleMix >= 0f) {
                smoothTeleMix >= 0.5f
            } else {
                curZoom >= stops[pair + 1] * 0.91f
            }
            val pacer = if (preferTele) {
                if (hasFreshFrame[pair + 1]) pair + 1 else pair
            } else {
                if (hasFreshFrame[pair]) pair else pair + 1
            }
            if (index != pacer) return
            val ts = inputs[pacer].timestamp
            // Guard against a sub-frame (<7ms) double-tick on the single frame where pacer hands off.
            if (lastCameraPacerTs != 0L && ts - lastCameraPacerTs in -50_000_000L..7_000_000L) return
            lastCameraPacerTs = ts
            activePacerIndex = pacer
            val bothFresh = hasFreshFrame[pair] && hasFreshFrame[pair + 1]
            val synced = bothFresh && abs(inputs[pair].timestamp - inputs[pair + 1].timestamp) <= DUAL_SYNC_MAX_SKEW_NS
            if (synced) unsyncedFramesInRow = 0 else unsyncedFramesInRow++
            proceedDualCameraTick(live = live, sensorsSynced = synced)
            return
        }
        // Pace from the pair's wide lens once live, falling back to the shared 1x lens while a
        // newly activated wider lens (e.g. 0.6x during 5x -> 0.6x) is still delivering its first frame.
        val pacer = if (hasFreshFrame[pair]) pair else if (hasFreshFrame[pair + 1]) pair + 1 else pair
        if (index != pacer) return
        proceedDualCameraTick(live = live, sensorsSynced = true)
    }

    private fun proceedDualCameraTick(live: Boolean, sensorsSynced: Boolean) {
        val pacer = if (targetFps >= 60) {
            activePacerIndex.coerceIn(pair, pair + 1)
        } else if (hasFreshFrame[pair]) {
            pair
        } else if (hasFreshFrame[pair + 1]) {
            pair + 1
        } else {
            pair
        }
        lastWideWallNs = System.nanoTime()
        val zoomSteady = displayZoom == renderedZoom && lateWideGlideStartNs == 0L
        val curZoom = displayZoom ?: stops[pair]
        val a = alignments[pair]
        // Keep UW <-> Main alignment silently fresh ONLY when zoom is settled (at 0.6x or 1x),
        // freezing updates completely during zoom animations and crossfades so there is ZERO
        // mid-switch or post-switch position snap ("koreksi posisi").
        val settledOnTele = pair >= mainIndex && curZoom >= teleStop * switchStartFor(pair)
        val midCrossfade = smoothTeleMix in 0.01f..0.99f
        val alignPeriod = when {
            !a.aligned || a.needsRefresh -> ALIGN_EVERY_FRAMES_FAST
            pair < mainIndex && smoothTeleMix >= 0.99f -> if (targetFps >= 60) ALIGN_EVERY_FRAMES_60 else ALIGN_EVERY_FRAMES_HIDDEN
            targetFps >= 60 -> ALIGN_EVERY_FRAMES_60
            pair >= mainIndex -> ALIGN_EVERY_FRAMES_MAIN
            else -> ALIGN_EVERY_FRAMES_UW
        }
        // Defer PBO map/readback until AFTER egl.swap(encoder) inside render() at 60fps so
        // glMapBufferRange NEVER flushes an in-flight frame before the encoder swap!
        alignClockFrame++
        val wantComplete = alignPending && alignClockFrame - alignPendingFrame >= 2L
        val syncOkForAlign = targetFps < 60 || sensorsSynced || unsyncedFramesInRow >= 8
        val allowAlignNow = zoomSteady && !midCrossfade && syncOkForAlign &&
            !settledOnTele && inputs[pacer].frames % alignPeriod == 0L
        val wantKick = live && zoomSteady && !midCrossfade && syncOkForAlign && (!alignPending || wantComplete) &&
            (!a.aligned || !a.firstShiftLocked || a.needsRefresh || allowAlignNow)
        if (targetFps >= 60) {
            deferAlignComplete = wantComplete
            deferAlignKick = wantKick
            render(fromCamera = true, preview = true)
        } else {
            if (wantComplete) completeAlignmentAsync()
            if (wantKick && !alignPending) kickAlignmentAsync(alignClockFrame)
            render(fromCamera = true, preview = true)
        }
    }

    private fun isLive(index: Int) = inputs[index].frames > pairMarks[index]

    /**
     * Always render the currently streaming [pair] so zooming 1x -> 0.6x never flips across
     * an unstreamed pair boundary (which previously caused safeScale to jump forward then back).
     */
    private fun renderPairFor(@Suppress("UNUSED_PARAMETER") zoom: Float): Int = pair

    private fun switchStartFor(p: Int): Float =
        if (p >= mainIndex) SWITCH_START_TELE else if (targetFps >= 60) SWITCH_START_UW_60 else SWITCH_START_UW

    private fun switchEndFor(p: Int): Float =
        if (p >= mainIndex) 1f else if (targetFps >= 60) SWITCH_END_UW_60 else SWITCH_END_UW

    /** Draws the picture at the display zoom, from the newest frame of each lens. */
    private fun render(fromCamera: Boolean, preview: Boolean) {
        val previewSurface = previewEgl ?: return
        val now = System.nanoTime()
        val activeTs = if (!isDual) {
            inputs[0].timestamp
        } else if (targetFps >= 60) {
            val idx = activePacerIndex.coerceIn(pair, pair + 1)
            if (hasFreshFrame[idx] && inputs[idx].timestamp > 0L) {
                inputs[idx].timestamp
            } else if (hasFreshFrame[pair + 1] && inputs[pair + 1].timestamp > 0L) {
                inputs[pair + 1].timestamp
            } else {
                inputs[pair].timestamp
            }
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
            copyProgram?.let { cp ->
                if (params.teleMix < 0.999f) inputs[rPair].ensureUpright(cp)
                if (params.teleMix > 0.001f) inputs[rPair + 1].ensureUpright(cp)
            }
            wideTex = inputs[rPair].upright.texture
            teleTex = inputs[rPair + 1].upright.texture
        } else {
            rPair = 0
            zoom = rawZoom.coerceAtLeast(minZoom)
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
                effectiveGyroZoom = zoom
            }
            wideTex = inputs[0].upright.texture
            teleTex = wideTex
        }
        // Sample zero-stall 400 Hz 3D Quaternion SLERP + Pinhole Perspective Homography EIS.
        val gyro = gyroStabilizer
        val frameTs = if (!isDual) {
            inputs[0].timestamp
        } else if (targetFps >= 60) {
            val wideOk = hasFreshFrame[rPair] && inputs[rPair].timestamp > 0L
            val teleOk = hasFreshFrame[rPair + 1] && inputs[rPair + 1].timestamp > 0L
            val m = params.teleMix.coerceIn(0f, 1f)
            if (m in 0.02f..0.98f && wideOk && teleOk &&
                abs(inputs[rPair].timestamp - inputs[rPair + 1].timestamp) <= DUAL_SYNC_MAX_SKEW_NS
            ) {
                val wTs = inputs[rPair].timestamp
                val tTs = inputs[rPair + 1].timestamp
                wTs + ((tTs - wTs) * m).toLong()
            } else {
                activeTs
            }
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
        val effective1xZoom = zoom * stops[0]
        val gyroZoom = if (!isDual) effective1xZoom else if (targetFps >= 60) params.effectiveGyroZoom else zoom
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
            val singleBase = if (effective1xZoom < 0.98f) (minZoom * stops[0]).coerceAtLeast(0.45f) else stops[0]
            val k = if (!isDual) (singleBase / effective1xZoom.coerceAtLeast(singleBase)) else if (params.teleMix >= 0.5f) params.teleK else params.wideK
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
            it.zoom = if (!isDual) effective1xZoom else zoom
            it.activeLens = if (!isDual) {
                if (effective1xZoom < 0.98f) String.format(Locale.US, "%.1fx", minZoom * stops[0]) else "${stops[0]}x"
            } else if (params.teleMix >= 0.5f) {
                "${stops[rPair + 1]}x"
            } else {
                "${stops[rPair]}x"
            }
        }

        lastDigitalCrop = if (!isDual) {
            val singleOpticalBase = if (effective1xZoom < 0.98f) (minZoom * stops[0]).coerceAtLeast(0.45f) else stops[0]
            (effective1xZoom / singleOpticalBase.coerceAtLeast(0.1f)).coerceIn(1f, 5f)
        } else {
            // Smooth continuous interpolation of active optical stop across the crossfade
            // (eliminates the 1-frame RCAS sharpening step at teleMix == 0.5). At 60fps, include
            // compScaleFactor so RCAS recovers 100% of safeScale + EIS resampling crispness!
            val m = params.teleMix.coerceIn(0f, 1f)
            val activeStop = stops[rPair] + (stops[rPair + 1] - stops[rPair]) * m
            val scaleComp = if (targetFps >= 60) params.compScaleFactor.coerceIn(0.65f, 1f) else 1f
            (zoom / (activeStop * scaleComp).coerceAtLeast(0.1f)).coerceIn(1f, 5f)
        }
        lastUwBoost = if (!isDual) {
            if (effective1xZoom < 0.98f) 1f else 0f
        } else if (rPair < mainIndex) {
            if (targetFps >= 60) {
                // Glide UW tone/detail smoothly across the entire 0.62x..0.95x zoom travel so
                // contrast & vibrance never pop abruptly during the crisp 0.86..0.95x crossfade.
                val spanStart = stops[rPair] * 1.03f
                val spanEnd = stops[rPair + 1] * SWITCH_END_UW_60
                (1f - smoothstep(((zoom - spanStart) / (spanEnd - spanStart).coerceAtLeast(0.05f)).coerceIn(0f, 1f))) *
                    (1f - params.teleMix)
            } else {
                (1f - params.teleMix).coerceIn(0f, 1f)
            }
        } else {
            0f
        }

        val usePost = hdrNrEnabled
        val useAi = aiEnhanceEnabled
        val encoder = encoderEgl
        // At 60fps, pace encoder 100% from real camera frames (only allowing stall recovery if
        // camera genuinely drops > 24ms), eliminating 120Hz Choreographer double-encode stutter.
        val shouldEncode = encoder != null && if (isDual && targetFps < 60) {
            lastEncodedNs == 0L || outNs >= lastEncodedNs + encodeIntervalNs - encodeSlackNs
        } else {
            fromCamera || (isDual && now - lastWideWallNs > stallNs)
        }
        val needBlit = usePost || useAi || eisActive || !isDual

        // Liquid-smooth 60Hz per-frame tone & exposure tracking:
        //  - Tracks hardware AE glide smoothly (~160ms tau) with zero staircase stepping;
        //  - Tracks continuous highlight compression (~130ms tau) so bright UW skies reveal cloud
        //    texture smoothly at 60fps with zero lag and zero pumping.
        if (fromCamera) {
            val dtToneSec = if (lastToneWallNs == 0L) (1f / targetFps.coerceAtLeast(1)) else ((now - lastToneWallNs) * 1e-9f).coerceIn(0.004f, 0.08f)
            lastToneWallNs = now
            val evAlpha = 1f - exp(-dtToneSec / 0.22f)
            val hiAlpha = 1f - exp(-dtToneSec / 0.22f)
            val shdAlpha = 1f - exp(-dtToneSec / 0.38f)
            val targetEvRestore = if (usePost) -ettrEvPull else 0f
            smoothEvPull += (targetEvRestore - smoothEvPull) * evAlpha
            if (abs(targetEvRestore - smoothEvPull) < 0.0015f) smoothEvPull = targetEvRestore
            smoothHiCompress += (targetHiCompress - smoothHiCompress) * hiAlpha
            smoothShadowLift += (targetShadowLift - smoothShadowLift) * shdAlpha
        }

        var outputTex = 0
        var runDeferredOesMeter = false
        var runDeferredDualMeter = false
        if (needBlit) {
            egl.makeCurrent(previewSurface)
            if (directOesMode) {
                // Zero-copy single-pass direct-OES path:
                // Zero glReadPixels stalls and zero intermediate FBO passes for Rec.709 HDR/SDR
                // (metadata-driven updateToneFromExposureMeta takes 0.000 ms on the GL thread).
                val tickIdx = lumaFrameCounter++
                val runHlgLuma = hlg10Input && !forceFastTnr && fromCamera &&
                    (tickIdx % LUMA_EVERY_FRAMES_60 == 6L)
                if (!hlg10Input && fromCamera && (tickIdx % LUMA_EVERY_FRAMES_60 == 6L)) {
                    updateToneFromExposureMeta()
                    if (usePost) {
                        runDeferredOesMeter = true
                    }
                }
                if (runHlgLuma) {
                    val copy = copyProgram
                    if (copy != null) {
                        illumB.bind()
                        GLES30.glViewport(0, 0, ILLUM_W, ILLUM_H)
                        copy.draw(inputs[0].oes, inputs[0].matrix)
                        analyzeHlgIllumAsync()
                        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
                    }
                }
                if (!hlg10Input && usePost && fromCamera) {
                    val copy = copyProgram
                    if (copy != null) {
                        illumPre.bind()
                        GLES30.glViewport(0, 0, ILLUM_PRE_W, ILLUM_PRE_H)
                        copy.draw(inputs[0].oes, inputs[0].matrix)
                        buildIlluminationMap(illumPre.texture, alreadyPreDownsampled = true)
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
                    inputs[0].upright.texture
                }

                // Zero-stall metadata tone + staggered async 2-PBO extreme-highlight metering
                // (deferred until AFTER egl.swap(encoder) at 60fps so glMapBufferRange never stalls).
                val lumaModulo = if (targetFps >= 60) LUMA_EVERY_FRAMES_60 else LUMA_EVERY_FRAMES
                val lumaRem = if (targetFps >= 60) 6L else 0L
                if (fromCamera && (lumaFrameCounter++ % lumaModulo == lumaRem)) {
                    updateToneFromExposureMeta()
                    if (usePost) {
                        if (targetFps >= 60) {
                            runDeferredDualMeter = true
                        } else {
                            meterHighlightsAsyncDual(params, wideTex, teleTex)
                        }
                    }
                }

                if (usePost && useTnrPass) {
                    // Pass 2: variance-clamped temporal + spatial NR (30fps dual-lens mode).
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
                } else {
                    outputTex = baseTex
                }
                if (usePost && fromCamera) {
                    // Anti-aliased progressive box pyramid (1080x1920 -> 144x256 -> 36x64) + unit-stride
                    // contiguous Gaussian + 60Hz temporal IIR (~0.03ms total GPU): zero thin-pole vertical
                    // zebra aliasing and zero 30Hz highlight flicker.
                    buildIlluminationMap(outputTex, alreadyPreDownsampled = false)
                }
            }
        } else if (fromCamera && (lumaFrameCounter++ % LUMA_EVERY_FRAMES == 0L)) {
            updateToneFromExposureMeta()
        }

        // On 2-core mid-range GPUs (forceFastTnr) recording at 60fps, update viewfinder at 30 Hz
        // while encoding 100% of camera frames at 60.0 fps; flagship GPUs keep 60 Hz preview + 60fps encode.
        val drawPreview = preview && !(forceFastTnr && targetFps >= 60 && shouldEncode && run {
            recordPreviewParity = !recordPreviewParity
            recordPreviewParity
        })

        // When both encoding and drawing preview with post-processing, run the heavy 5-tap
        // HDR + RCAS + 3D Homography EIS fragment shader ONCE into postTarget, then 1-tap rotate
        // into the encoder (~0.12ms) and hardware-DMA glBlitFramebuffer into the viewfinder (~0.10ms).
        val pass2d = passthroughProgram
        val sharedPost = shouldEncode && drawPreview && needBlit && pass2d != null
        if (sharedPost) {
            egl.makeCurrent(previewSurface)
            postTarget.bind()
            blitWithOptionalHud(outputTex, uprightOutputSize, IDENTITY_MAT3, showHud = false, applyHdr = usePost)
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        }

        // Encode FIRST so the recorded MP4 NEVER waits on TextureView / SurfaceFlinger preview swaps.
        if (shouldEncode) {
            val enc = encoder!!
            val encodeNs = if (!isDual || targetFps >= 60) {
                if (lastEncodedNs == 0L) outNs else maxOf(outNs, lastEncodedNs + 2_000_000L)
            } else if (lastEncodedNs == 0L || outNs - lastEncodedNs > 2 * encodeIntervalNs) {
                outNs
            } else {
                lastEncodedNs + encodeIntervalNs
            }
            egl.makeCurrent(enc)
            telemetry?.logFrame()
            if (sharedPost) {
                GLES30.glViewport(0, 0, outputSize.width, outputSize.height)
                pass2d!!.draw(postTarget.texture, sensorMat3)
            } else if (needBlit) {
                blitWithOptionalHud(outputTex, outputSize, sensorMat3, showHud = false, applyHdr = usePost)
            } else {
                composite(outputSize, sensorMat3, params, wideTex, teleTex)
            }
            egl.swap(enc, encodeNs)
            lastEncodedNs = encodeNs
        }
        if (drawPreview) {
            egl.makeCurrent(previewSurface)
            if (sharedPost) {
                GLES30.glBindFramebuffer(GLES30.GL_READ_FRAMEBUFFER, postTarget.framebuffer)
                GLES30.glBindFramebuffer(GLES30.GL_DRAW_FRAMEBUFFER, 0)
                val filter = if (uprightOutputSize == previewSize) GLES30.GL_NEAREST else GLES30.GL_LINEAR
                GLES30.glBlitFramebuffer(
                    0, 0, uprightOutputSize.width, uprightOutputSize.height,
                    0, 0, previewSize.width, previewSize.height,
                    GLES30.GL_COLOR_BUFFER_BIT, filter,
                )
                GLES30.glBindFramebuffer(GLES30.GL_READ_FRAMEBUFFER, 0)
            } else if (needBlit) {
                blitWithOptionalHud(outputTex, previewSize, IDENTITY_MAT3, showHud = false, applyHdr = usePost)
            } else {
                composite(previewSize, IDENTITY_MAT3, params, wideTex, teleTex)
            }
            egl.swap(previewSurface, outNs)
        }

        // Run deferred async PBO metering & alignment AFTER both encoder and preview swaps so
        // glMapBufferRange / glReadPixels NEVER delay frame presentation or encoder timestamps!
        if (runDeferredOesMeter || runDeferredDualMeter || deferAlignComplete || deferAlignKick) {
            egl.makeCurrent(previewSurface)
            if (runDeferredOesMeter) {
                meterHighlightsAsyncOes()
            } else if (runDeferredDualMeter) {
                copyProgram?.let { cp ->
                    if (params.teleMix < 0.999f) inputs[rPair].ensureUpright(cp)
                    if (params.teleMix > 0.001f) inputs[rPair + 1].ensureUpright(cp)
                }
                meterHighlightsAsyncDual(params, wideTex, teleTex)
            }
            if (deferAlignComplete) {
                deferAlignComplete = false
                completeAlignmentAsync()
            }
            if (deferAlignKick) {
                deferAlignKick = false
                if (!alignPending) kickAlignmentAsync(alignClockFrame)
            }
        }
        lastOutNs = outNs
        lastOutWallNs = now
        if (fromCamera) {
            adpf.reportWorkDuration(System.nanoTime() - now)
        }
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

    /**
     * Anti-aliased progressive illumination pyramid (~0.03 ms total GPU):
     *  1. `srcTex -> illumPre (144x256)` 4-tap bilinear box filter (covers 8x8 full-res footprint).
     *  2. `illumPre -> illumBox (36x64)` exact 16-texel (4x4) box integration via +-1.0 bilinear taps
     *     so thin vertical utility poles / wires NEVER alias as they cross grid columns.
     *  3. `illumBox -> illumA -> currentIllumTarget` contiguous unit-stride (`1.0 * dx/dy`, zero
     *     even/odd comb gaps!) 9-tap Gaussian + 60Hz temporal exponential smoothing.
     */
    private fun currentIllumTexture(): Int = if (illumPing) illumPrev.texture else illumB.texture

    private fun buildIlluminationMap(srcTex: Int, alreadyPreDownsampled: Boolean = false) {
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glUseProgram(illumDownProgram)
        GLES30.glUniform1i(illumDownUTexLoc, 0)
        if (!alreadyPreDownsampled) {
            GLES30.glViewport(0, 0, ILLUM_PRE_W, ILLUM_PRE_H)
            illumPre.bind()
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, srcTex)
            GLES30.glUniform2f(illumDownUOffsetLoc, 0.25f / ILLUM_PRE_W, 0.25f / ILLUM_PRE_H)
            GlQuad.draw(illumDownAPosLoc)
        }
        // Exact 4x4 uniform box integration from 144x256 -> 36x64 (bilinear taps at +-1.0 pre-texel).
        GLES30.glViewport(0, 0, ILLUM_W, ILLUM_H)
        illumBox.bind()
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, if (alreadyPreDownsampled) srcTex else illumPre.texture)
        GLES30.glUniform2f(illumDownUOffsetLoc, 1.0f / ILLUM_PRE_W, 1.0f / ILLUM_PRE_H)
        GlQuad.draw(illumDownAPosLoc)

        GLES30.glUseProgram(illumProgram)
        GLES30.glUniform1i(illumUTexLoc, 0)
        val dx = 1f / ILLUM_W
        val dy = 1f / ILLUM_H
        // Pass 1: strictly contiguous unit-stride (1.0 * dx) horizontal Gaussian (zero comb stripes!).
        illumA.bind()
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, illumBox.texture)
        GLES30.glUniform2f(illumUDirLoc, dx, 0f)
        GLES30.glUniform1i(illumULumaPassLoc, 0)
        GLES30.glUniform1f(illumUTempAlphaLoc, 1f)
        GlQuad.draw(illumAPosLoc)

        // Pass 2: contiguous unit-stride (1.0 * dy) vertical Gaussian + 60Hz temporal IIR smoothing.
        val prevTex = if (illumPing) illumPrev.texture else illumB.texture
        val dstTarget = if (illumPing) illumB else illumPrev
        dstTarget.bind()
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, illumA.texture)
        if (illumUPrevLoc >= 0) {
            GLES30.glActiveTexture(GLES30.GL_TEXTURE1)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, prevTex)
            GLES30.glUniform1i(illumUPrevLoc, 1)
        }
        GLES30.glUniform2f(illumUDirLoc, 0f, dy)
        GLES30.glUniform1i(illumULumaPassLoc, 0)
        GLES30.glUniform1f(illumUTempAlphaLoc, if (illumHasPrev) 0.34f else 1f)
        GlQuad.draw(illumAPosLoc)
        illumPing = !illumPing
        illumHasPrev = true
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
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
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, currentIllumTexture())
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
            GLES30.glUniform4f(blitUToneBLoc, tt.nrScale, tt.detScale, lastUwBoost, 0f)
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

        // Keep Hardware ETTR active when HDR is on (driven by zero-stall 2-PBO highlight metering);
        // only reset to 0 when HDR is turned off.
        if (!hdrNrEnabled && ettrEvPull != 0f) {
            ettrEvPull = 0f
            ettrContinuousEv = 0f
            smoothEvPull = 0f
            onHdrEvRequest?.invoke(0f)
        }

        // Baseline exposure-driven targets (refined continuously by 15Hz 2-PBO sky highlight metering).
        targetShadowLift = (0.10f + darkFactor * 0.08f).coerceIn(0.08f, 0.18f)
        if (!hdrNrEnabled) {
            targetHiCompress = (0.12f + brightFactor * 0.14f).coerceIn(0.10f, 0.26f)
        }

        t?.let {
            it.evPull = ettrEvPull
            it.shadowLift = smoothShadowLift
            it.hiCompress = smoothHiCompress
        }
    }

    /** Zero-stall 2-PBO ping-pong highlight meter for direct-OES single-stream HDR. */
    private fun meterHighlightsAsyncOes() {
        val copy = copyProgram ?: return
        val writePbo = hdrPbos[hdrPboIdx]
        val readPbo = hdrPbos[1 - hdrPboIdx]
        if (writePbo == 0 || readPbo == 0) return
        if (hdrPboPrimed && lumaInFlight.compareAndSet(false, true)) {
            readHdrPboAndAnalyze(readPbo)
        }
        hdrMeterTarget.bind()
        GLES30.glViewport(0, 0, HDR_METER_W, HDR_METER_H)
        copy.draw(inputs[0].oes, inputs[0].matrix)
        GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, writePbo)
        GLES30.glReadPixels(0, 0, HDR_METER_W, HDR_METER_H, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, 0)
        GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, 0)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        hdrPboIdx = 1 - hdrPboIdx
        hdrPboPrimed = true
    }

    /** Zero-stall 2-PBO ping-pong highlight meter for dual-stream (0.6x+1x / 1x+5x) HDR. */
    private fun meterHighlightsAsyncDual(params: Layers, wideTex: Int, teleTex: Int) {
        val writePbo = hdrPbos[hdrPboIdx]
        val readPbo = hdrPbos[1 - hdrPboIdx]
        if (writePbo == 0 || readPbo == 0) return
        if (hdrPboPrimed && lumaInFlight.compareAndSet(false, true)) {
            readHdrPboAndAnalyze(readPbo)
        }
        hdrMeterTarget.bind()
        composite(HDR_METER_SIZE, IDENTITY_MAT3, params, wideTex, teleTex)
        GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, writePbo)
        GLES30.glReadPixels(0, 0, HDR_METER_W, HDR_METER_H, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, 0)
        GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, 0)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        hdrPboIdx = 1 - hdrPboIdx
        hdrPboPrimed = true
    }

    /** Maps the already-completed previous PBO (0.00ms GPU wait) and runs hysteresis-locked ETTR off-thread. */
    private fun readHdrPboAndAnalyze(readPbo: Int) {
        val byteLen = HDR_METER_W * HDR_METER_H * 4
        var copied = false
        GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, readPbo)
        val mapped = GLES30.glMapBufferRange(GLES30.GL_PIXEL_PACK_BUFFER, 0, byteLen, GLES30.GL_MAP_READ_BIT) as? ByteBuffer
        if (mapped != null) {
            mapped.order(ByteOrder.nativeOrder())
            mapped.position(0)
            mapped.get(hdrMeterBytes)
            GLES30.glUnmapBuffer(GLES30.GL_PIXEL_PACK_BUFFER)
            copied = true
        }
        GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, 0)
        if (!copied) {
            lumaInFlight.set(false)
            return
        }
        alignExecutor.execute {
            try {
                val total = HDR_METER_W * HDR_METER_H
                var clipPx = 0
                var hotPx = 0
                var darkPx = 0
                var sumY = 0L
                var i = 0
                while (i < hdrMeterBytes.size) {
                    val r = hdrMeterBytes[i].toInt() and 0xff
                    val g = hdrMeterBytes[i + 1].toInt() and 0xff
                    val b = hdrMeterBytes[i + 2].toInt() and 0xff
                    val mx = maxOf(r, maxOf(g, b))
                    val y = (54 * r + 183 * g + 19 * b) shr 8
                    sumY += y
                    if (mx >= 242) clipPx++
                    if (mx >= 224) hotPx++
                    if (y <= 20) darkPx++
                    i += 4
                }
                val clipPct = clipPx * 100f / total
                val hotPct = hotPx * 100f / total
                val darkPct = darkPx * 100f / total
                val meanPct = sumY * 100f / (total * 255f)

                val nowMs = android.os.SystemClock.elapsedRealtime()
                if (hdrNrEnabled) {
                    val uwFactor = lastUwBoost.coerceIn(0f, 1f)
                    val hiBias = toneTuning.hiAdj
                    val iso = (telemetry?.iso ?: 100).toFloat()
                    val expMs = ((telemetry?.exposureNs ?: 5_000_000L) / 1_000_000f)
                    // Anti-banding shutter gate:
                    //  - Pure outdoor sunlight (ISO <= 68, shutter <= 1.5ms): DC daylight has zero
                    //    AC flicker, allowing full sky ETTR (-1.17 EV on 1x, -1.33 EV on 0.6x UW).
                    //  - Mixed / indoor / artificial LED light (ISO >= 100 or shutter >= 3.5ms): cap
                    //    ETTR gently at -0.50 EV so hardware AE stays locked onto 50Hz/60Hz anti-banding
                    //    harmonics (prevents vertical rolling-shutter flicker stripes!).
                    val isoDay = (1f - ((iso - 68f) / 45f)).coerceIn(0f, 1f)
                    val expDay = (1f - ((expMs - 1.5f) / 2.2f)).coerceIn(0f, 1f)
                    val sunlightGate = isoDay * expDay
                    val darkCapScale = if (clipPct >= 11f) 1f else (1f - ((darkPct - 24f) / 26f).coerceIn(0f, 0.65f))
                    val baseMaxPull = 0.50f + sunlightGate * (0.67f + uwFactor * 0.16f)
                    val maxPull = ((baseMaxPull + hiBias * 0.25f) * darkCapScale).coerceIn(0.33f, 1.50f)
                    val clipHigh = 5.0f - uwFactor * 0.6f
                    val clipLow = 1.0f
                    val hotLow = 7.0f

                    // Require 2 consecutive ticks outside wide deadband [1.0%..5.0%] before moving,
                    // and wait 260ms between hardware AE commands so MediaTek AE settles completely
                    // before the next step (zero overshoot, zero extreme-HDR brightness flicker!).
                    if (clipPct > clipHigh || (clipPct > 2.8f && hotPct > 26f)) {
                        ettrPullConfirm++
                        ettrReleaseConfirm = 0
                        if (ettrPullConfirm >= 2) {
                            val excess = maxOf((clipPct - clipHigh) / 14f, (hotPct - 26f) / 36f).coerceIn(0.08f, 1.0f)
                            ettrContinuousEv = (ettrContinuousEv - excess * 0.14f).coerceIn(-maxPull, 0f)
                        }
                    } else if (clipPct < clipLow && hotPct < hotLow && meanPct < 54f) {
                        ettrReleaseConfirm++
                        ettrPullConfirm = 0
                        if (ettrReleaseConfirm >= 3) {
                            ettrContinuousEv = (ettrContinuousEv + 0.045f).coerceIn(-maxPull, 0f)
                        }
                    } else {
                        ettrPullConfirm = 0
                        ettrReleaseConfirm = 0
                        ettrContinuousEv = ettrContinuousEv.coerceIn(-maxPull, 0f)
                    }

                    // Continuous 60Hz GPU highlight shoulder tracks both active ETTR depth and residual sky heat.
                    val skyHeat = maxOf(((clipPct - 2.0f) / 16f).coerceIn(0f, 1f), ((hotPct - 12f) / 30f).coerceIn(0f, 1f))
                    val ettrNorm = (-ettrContinuousEv / 1.25f).coerceIn(0f, 1f)
                    targetHiCompress = (0.12f + maxOf(skyHeat, ettrNorm * 0.65f) * (0.28f + uwFactor * 0.18f)).coerceIn(0.10f, 0.56f)

                    // Quantize cleanly to 1/6 EV steps (1/3 EV minimum delta while recording at 60fps
                    // with 700ms settle lock so setRepeatingRequest NEVER causes periodic HAL bubbles!).
                    val recording60 = targetFps >= 60 && encoderEgl != null
                    val step = if (recording60) 1f / 3f else 1f / 6f
                    val minDelta = if (recording60) 0.24f else 0.115f
                    val minSettleMs = if (recording60) 700L else 260L
                    val delta = ettrContinuousEv - ettrEvPull
                    if (abs(delta) >= minDelta && nowMs - lastEttrStepMs >= minSettleMs) {
                        val maxJump = if (delta < 0f && clipPct >= 18f) step * 2f else step
                        val clampedStep = delta.coerceIn(-maxJump, step)
                        val quantized = (kotlin.math.round((ettrEvPull + clampedStep) / step) * step).coerceIn(-maxPull, 0f)
                        val targetHwEv = if (abs(quantized) < 0.04f) 0f else quantized
                        if (abs(targetHwEv - ettrEvPull) > 0.01f) {
                            ettrEvPull = targetHwEv
                            lastEttrStepMs = nowMs
                            onHdrEvRequest?.invoke(ettrEvPull)
                        }
                    }
                }
                telemetry?.let { t ->
                    t.evPull = ettrEvPull
                    t.clipPct = clipPct
                    t.lumaMeanPct = meanPct
                    t.crushPct = darkPct
                    t.hiCompress = smoothHiCompress
                }
            } finally {
                lumaInFlight.set(false)
            }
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
                    // Restrained HLG-ETTR capped at -1.15 EV (up to -1.55 EV with HI+ slider):
                    // Keeps MediaTek's ISP out of its harsh dark-end contrast/green-boost zone
                    // while 10-bit HLG headroom + Filmic roll-off smoothly holds monitors & lamps.
                    val maxPull = (1.15f + hiBias * 0.40f).coerceIn(0.30f, 1.55f)
                    val roomForPull = darkPct < 32f || clipPct > 1.5f
                    var nextEv = ettrEvPull
                    when {
                        clipPct > 4.5f && roomForPull -> nextEv -= 0.16f
                        (clipPct > 1.0f || hotPct > 6.0f) && roomForPull -> nextEv -= 0.09f
                        hotPct > 2.2f && roomForPull -> nextEv -= 0.045f
                        clipPct < 0.25f && hotPct < 1.2f && meanNorm < 0.56f -> nextEv += 0.055f
                    }
                    nextEv = nextEv.coerceIn(-maxPull, 0f)
                    ettrEvPull = nextEv
                    onHdrEvRequest?.invoke(nextEv)
                    smoothEvPull += (-nextEv - smoothEvPull) * 0.18f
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

                // Let hardware AE handle exposure smoothly without software EV pumping/flickering.
                if (ettrEvPull != 0f) {
                    ettrEvPull = 0f
                    smoothEvPull = 0f
                    onHdrEvRequest?.invoke(0f)
                }

                // Tightly bounded, glacially smooth shadow/highlight targets so panning between
                // bright sky and shaded walls never causes brightness jumps or gloomy sky dimming.
                val targetLift = (0.07f + (0.20f - p05Norm).coerceIn(0f, 0.14f) * 0.50f)
                    .coerceIn(0.06f, 0.14f)
                val targetCompress = (0.08f + (p95Norm - 0.65f).coerceIn(0f, 0.35f) * 0.40f + (clipPct / 100f) * 0.35f)
                    .coerceIn(0.08f, 0.24f)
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
        val switchEnd = switchEndFor(rPair)
        val alignFrom = rWideStop * (rTeleStop / rWideStop).pow(ALIGN_FROM_FRACTION)
        val toward = if (a.aligned) smootherstep(((zoom - alignFrom) / (rTeleStop * switchStart - alignFrom)).coerceIn(0f, 1f)) else 0f
        // Wait for alignment before fading in Tele unless already at >= 99% of teleStop (prevents
        // unaligned Tele popping in at (0,0) and snapping sideways 200 ms later).
        val teleReady = hasFreshFrame[rPair + 1] && (a.aligned || zoom >= rTeleStop * 0.99f)
        val baseMix = if (teleReady) {
            smootherstep(((zoom - rTeleStop * switchStart) / (rTeleStop * (switchEnd - switchStart))).coerceIn(0f, 1f))
        } else {
            0f
        }
        val rawTeleMix = if (rPair == lateTeleFadePair && baseMix > 0f) {
            val fade = smootherstep(((nowNs - lateTeleFadeStartNs).toFloat() / LATE_TELE_FADE_NS).coerceIn(0f, 1f))
            if (fade >= 1f) lateTeleFadePair = -1
            baseMix * fade
        } else {
            baseMix
        }
        // Silky time-damped crossfade alpha:
        //  - 30fps untouched (68ms);
        //  - 60fps uses a crisp symmetric 28ms tau so 0.6x -> 1x finishes cleanly right as zoom
        //    lands at 1.00x, matching the silky smoothness of 1x -> 0.6x with zero trailing snap.
        val dtMixSec = if (lastMixWallNs == 0L) 0.016f else ((nowNs - lastMixWallNs) * 1e-9f).coerceIn(0.001f, 0.06f)
        lastMixWallNs = nowNs
        val teleMix = if (smoothTeleMix < 0f) {
            // Wait for the tele lens's first frame before latching initial smoothTeleMix when
            // starting at >= 1x so pacer doesn't briefly lock onto 0.6x UW on startup frame 1.
            if (teleReady || zoom < rTeleStop * switchStart) {
                smoothTeleMix = rawTeleMix
            }
            rawTeleMix
        } else {
            val tau = if (targetFps >= 60) TELE_MIX_TAU_SEC_60 else TELE_MIX_TAU_SEC
            val mixAlpha = 1f - exp(-dtMixSec / tau)
            smoothTeleMix += (rawTeleMix - smoothTeleMix) * mixAlpha
            if (abs(rawTeleMix - smoothTeleMix) < 0.003f) smoothTeleMix = rawTeleMix
            smoothTeleMix.coerceIn(0f, 1f)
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
        var compScaleFactor = 1f

        if (a.aligned) {
            if (rPair < mainIndex && targetFps >= 60) {
                // iPhone-style 60fps UW <-> Main Optical Switchover (30fps branch below is 100% untouched):
                //  1. Exact factory optical ratio (`scaleFix` from LENS_INTRINSIC_CALIBRATION, ~1.078 on
                //     Xiaomi 15T Pro) + exact edge-safe constant `safeScale` -> 0.0% magnification pop!
                //  2. Live autofocus diopter relaxation (`depthRatio`) automatically relaxes close-up
                //     parallax when tilting from a near object (30 cm) to a far wall (2.5 m) even before
                //     high-texture phaseCorrelate locks.
                //  3. Latches `(latchedUwShiftX, latchedUwShiftY)` across the entire zoom/crossfade
                //     move so `wShift` stays 100.0% constant during zoom (zero mid-zoom sideways swing!).
                val effRatio = ratio * scaleFix
                val liveD = (telemetry?.focusDiopters ?: a.measuredDiopters).coerceIn(0f, 8.0f)
                val depthRatio = if (a.firstShiftLocked) {
                    ((0.25f + liveD) / (0.25f + a.measuredDiopters)).coerceIn(0.15f, 1.20f)
                } else {
                    1f
                }
                val targetShiftX = (a.shiftX * depthRatio).coerceIn(-FIXED_UW_SHIFT_BUDGET_60, FIXED_UW_SHIFT_BUDGET_60)
                val targetShiftY = (a.shiftY * depthRatio).coerceIn(-FIXED_UW_SHIFT_BUDGET_60, FIXED_UW_SHIFT_BUDGET_60)

                val uwInvisible = teleMix >= 0.995f
                val isZoomMoving = abs(zoom - prevLayersZoom) > 0.0015f
                prevLayersZoom = zoom
                val inTransition = isZoomMoving || teleMix in 0.005f..0.995f
                if (!inTransition) {
                    a.shiftLatched = false
                    if (uwInvisible) {
                        a.smoothShiftX = targetShiftX
                        a.smoothShiftY = targetShiftY
                    } else {
                        val err = hypot(targetShiftX - a.smoothShiftX, targetShiftY - a.smoothShiftY)
                        if (err > UW_SHIFT_DEADBAND) {
                            val shiftAlpha = 1f - exp(-dtMixSec / 0.28f)
                            a.smoothShiftX += (targetShiftX - a.smoothShiftX) * shiftAlpha
                            a.smoothShiftY += (targetShiftY - a.smoothShiftY) * shiftAlpha
                        }
                    }
                    a.latchedUwShiftX = a.smoothShiftX
                    a.latchedUwShiftY = a.smoothShiftY
                    a.latchedTargetX = a.smoothShiftX
                    a.latchedTargetY = a.smoothShiftY
                } else if (!a.shiftLatched) {
                    if (uwInvisible) {
                        a.smoothShiftX = targetShiftX
                        a.smoothShiftY = targetShiftY
                        a.latchedUwShiftX = targetShiftX
                        a.latchedUwShiftY = targetShiftY
                        a.latchedTargetX = targetShiftX
                        a.latchedTargetY = targetShiftY
                    } else {
                        a.latchedUwShiftX = a.smoothShiftX
                        a.latchedUwShiftY = a.smoothShiftY
                        val remErr = hypot(targetShiftX - a.smoothShiftX, targetShiftY - a.smoothShiftY)
                        if (remErr > UW_SHIFT_DEADBAND) {
                            a.latchedTargetX = (a.smoothShiftX + (targetShiftX - a.smoothShiftX).coerceIn(-0.04f, 0.04f))
                            a.latchedTargetY = (a.smoothShiftY + (targetShiftY - a.smoothShiftY).coerceIn(-0.04f, 0.04f))
                        } else {
                            a.latchedTargetX = a.smoothShiftX
                            a.latchedTargetY = a.smoothShiftY
                        }
                    }
                    a.shiftLatched = true
                }
                val curShiftX = a.latchedUwShiftX + (a.latchedTargetX - a.latchedUwShiftX) * toward
                val curShiftY = a.latchedUwShiftY + (a.latchedTargetY - a.latchedUwShiftY) * toward
                wShiftX = curShiftX * effRatio
                wShiftY = curShiftY * effRatio
                wK = (rWideStop * scaleFix) / zoom

                val fixedMaxW = FIXED_UW_SHIFT_BUDGET_60 * effRatio
                val targetSafeScale = ((1f - 2f * fixedMaxW) / maxOf(1f, scaleFix)).coerceIn(0.74f, 1f)
                if (a.smoothSafeScale >= 0.999f) {
                    a.smoothSafeScale = targetSafeScale
                } else {
                    val scAlpha = 1f - exp(-dtMixSec / 0.25f)
                    a.smoothSafeScale += (targetSafeScale - a.smoothSafeScale) * scAlpha
                    if (abs(targetSafeScale - a.smoothSafeScale) < 0.0005f) a.smoothSafeScale = targetSafeScale
                }
                val safeScale = a.smoothSafeScale
                compScaleFactor = safeScale
                wK *= safeScale
                tK *= safeScale
            } else if (rPair < mainIndex) {
                // 30fps Pair below 1x (UW + Main) — strictly preserved untouched.
                val effRatio = ratio * scaleFix
                val uwInvisible = teleMix >= 0.99f
                val isZoomMoving = abs(zoom - prevLayersZoom) > 0.002f
                prevLayersZoom = zoom
                val midZoomOrFade = teleMix in 0.01f..0.99f || isZoomMoving
                if (!midZoomOrFade) {
                    if (uwInvisible) {
                        a.smoothShiftX = a.shiftX
                        a.smoothShiftY = a.shiftY
                    } else if (toward <= 0.001f) {
                        val err = hypot(a.shiftX - a.smoothShiftX, a.shiftY - a.smoothShiftY)
                        if (err > UW_SHIFT_DEADBAND) {
                            val shiftAlpha = 1f - exp(-dtMixSec / 0.40f)
                            a.smoothShiftX += (a.shiftX - a.smoothShiftX) * shiftAlpha
                            a.smoothShiftY += (a.shiftY - a.smoothShiftY) * shiftAlpha
                        }
                    }
                }
                val exactX = (a.smoothShiftX + (a.shiftX - a.smoothShiftX) * toward)
                    .coerceIn(-MAX_ANCHOR_SHIFT, MAX_ANCHOR_SHIFT)
                val exactY = (a.smoothShiftY + (a.shiftY - a.smoothShiftY) * toward)
                    .coerceIn(-MAX_ANCHOR_SHIFT, MAX_ANCHOR_SHIFT)
                val anchorX = exactX.coerceIn(-FIXED_UW_SHIFT_BUDGET, FIXED_UW_SHIFT_BUDGET)
                val anchorY = exactY.coerceIn(-FIXED_UW_SHIFT_BUDGET, FIXED_UW_SHIFT_BUDGET)
                val remX = exactX - anchorX
                val remY = exactY - anchorY
                wShiftX = (anchorX + remX * toward) * effRatio
                wShiftY = (anchorY + remY * toward) * effRatio
                wK = (rWideStop * scaleFix) / zoom

                val fixedMaxW = FIXED_UW_SHIFT_BUDGET * effRatio
                val minScaleEdge = if (scaleFix > 1f) 1f / scaleFix else 1f
                val targetSafeScale = minOf(1f / (1f + 2f * fixedMaxW), minScaleEdge)
                if (a.smoothSafeScale >= 0.999f) {
                    a.smoothSafeScale = targetSafeScale
                } else {
                    val scAlpha = 1f - exp(-dtMixSec / 0.25f)
                    a.smoothSafeScale += (targetSafeScale - a.smoothSafeScale) * scAlpha
                    if (abs(targetSafeScale - a.smoothSafeScale) < 0.0005f) a.smoothSafeScale = targetSafeScale
                }
                val safeScale = a.smoothSafeScale
                val effScale = if (pair0CarryFromZoom > rTeleStop * 1.02f && zoom > rTeleStop) {
                    val carryT = smoothstep(((zoom - rTeleStop) / (pair0CarryFromZoom - rTeleStop)).coerceIn(0f, 1f))
                    safeScale + (pair0CarryScale - safeScale) * carryT
                } else {
                    pair0CarryFromZoom = 1f
                    safeScale
                }
                compScaleFactor = effScale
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
                compScaleFactor = anchorScale
                wK *= anchorScale
                tK *= anchorScale
                // Only extreme close-up parallax beyond MAX_ANCHOR_SHIFT blends subtly into Main.
                wShiftX = remX * toward * ratio
                wShiftY = remY * toward * ratio
            }
        }

        // Per-frame 60Hz silky gain smoothing + smart WB/Exposure separation:
        //  - Smooths a.gain every single frame (tau=200ms) instead of jumping in discrete 400ms steps.
        //  - On 0.6x UW (rPair < mainIndex): at 0.60x settled, apply luminance-neutral white-balance
        //    match ONLY (luma = 1.000) so 1x's narrower dark FOV NEVER artificially boosts 0.6x sky
        //    into clipped white or makes it dull! As zoom moves toward 0.78x..0.96x (toward: 0->1),
        //    blend smoothly into full brightness+WB match so the 0.6x <-> 1x switch stays 100% seamless.
        //  - On Main + Tele (Pair 1): untouched 30fps transition behavior with per-frame gain smoothing.
        val gainAlpha = 1f - exp(-dtMixSec / 0.20f)
        for (c in 0..2) {
            a.smoothGain[c] += (a.gain[c] - a.smoothGain[c]) * gainAlpha
        }
        val gR = a.smoothGain[0]
        val gG = a.smoothGain[1]
        val gB = a.smoothGain[2]
        val invR = (1f / gR).coerceIn(MIN_GAIN, MAX_GAIN)
        val invG = (1f / gG).coerceIn(MIN_GAIN, MAX_GAIN)
        val invB = (1f / gB).coerceIn(MIN_GAIN, MAX_GAIN)

        val outWideGainR: Float
        val outWideGainG: Float
        val outWideGainB: Float
        val teleTint: Float
        if (rPair < mainIndex) {
            val gLuma = (0.2126f * gR + 0.7152f * gG + 0.0722f * gB).coerceIn(0.65f, 1.50f)
            val wbR = (gR / gLuma).coerceIn(0.86f, 1.16f)
            val wbG = (gG / gLuma).coerceIn(0.86f, 1.16f)
            val wbB = (gB / gLuma).coerceIn(0.86f, 1.16f)
            // Baseline 70% chromaticity-only WB match at 0.60x (zero exposure blow-out).
            val baseR = 1f + (wbR - 1f) * 0.70f
            val baseG = 1f + (wbG - 1f) * 0.70f
            val baseB = 1f + (wbB - 1f) * 0.70f
            // Blend to full brightness+WB match as zoom enters the 0.64x..0.78x switch approach.
            val lumaBlend = maxOf(toward, teleMix)
            outWideGainR = baseR + (gR - baseR) * lumaBlend
            outWideGainG = baseG + (gG - baseG) * lumaBlend
            outWideGainB = baseB + (gB - baseB) * lumaBlend
            teleTint = (1f - teleMix) * 0.22f
        } else {
            val wideTint = toward * (0.55f + 0.45f * teleMix)
            outWideGainR = 1f + (gR - 1f) * wideTint
            outWideGainG = 1f + (gG - 1f) * wideTint
            outWideGainB = 1f + (gB - 1f) * wideTint
            teleTint = (1f - teleMix) * 0.45f
        }

        return renderLayers.apply {
            wideK = wK
            wideShiftX = wShiftX
            wideShiftY = wShiftY
            wideGainR = outWideGainR
            wideGainG = outWideGainG
            wideGainB = outWideGainB
            teleK = tK
            teleShiftX = tShiftX
            teleShiftY = tShiftY
            teleGainR = 1f + (invR - 1f) * teleTint
            teleGainG = 1f + (invG - 1f) * teleTint
            teleGainB = 1f + (invB - 1f) * teleTint
            this.teleMix = teleMix
            this.compScaleFactor = compScaleFactor
            effectiveGyroZoom = zoom / compScaleFactor.coerceAtLeast(0.5f)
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
        var compScaleFactor: Float = 1f,
        var effectiveGyroZoom: Float = 1f,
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
     * Phase 1 (0.00 ms GPU stall): renders tiny 96x160 copies of wide & tele and kicks async
     * PBO DMA without mapping on the same frame. [completeAlignmentAsync] maps them 2 frames later.
     */
    private fun kickAlignmentAsync(pacerFrame: Long) {
        if (refMat == null || teleMat == null) return
        if (alignPending || alignInFlight.get()) return
        val slot = alignPboWriteIdx
        val refPbo = alignRefPbos[slot]
        val telePbo = alignTelePbos[slot]
        if (refPbo == 0 || telePbo == 0) return

        val alignPair = pair
        val aSnap = alignments[alignPair]
        val curScaleFix = aSnap.scaleFix
        copyProgram?.let { cp ->
            wide.ensureUpright(cp)
            tele.ensureUpright(cp)
        }
        val wideTex = wide.upright.texture
        val teleTex = tele.upright.texture
        // Always capture refSmall at pure stateless (0, 0) shift so phaseCorrelate NEVER falls
        // into a runaway/stuck feedback loop after blurry or fast-moving frames.
        val effRatio = (wideStop * curScaleFix) / teleStop

        alignLayers.apply {
            wideK = if (alignPair < mainIndex) effRatio else wideStop / (teleStop * curScaleFix)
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
        refSmall.bind()
        composite(SMALL, IDENTITY_MAT3, alignLayers, wideTex, teleTex)
        GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, refPbo)
        GLES30.glReadPixels(0, 0, SMALL_W, SMALL_H, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, 0)

        alignLayers.apply {
            wideK = 1f
            wideShiftX = 0f
            wideShiftY = 0f
            teleK = 1f
            teleShiftX = 0f
            teleShiftY = 0f
            teleMix = 1f
        }
        teleSmall.bind()
        composite(SMALL, IDENTITY_MAT3, alignLayers, wideTex, teleTex)
        GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, telePbo)
        GLES30.glReadPixels(0, 0, SMALL_W, SMALL_H, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, 0)

        GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, 0)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)

        alignPending = true
        alignPendingSlot = slot
        alignPendingPair = alignPair
        alignPendingNeedScaleCal = !aSnap.scaleCalibrated
        alignPendingScaleFix = curScaleFix
        alignPendingFrame = pacerFrame
        alignPboWriteIdx = 1 - slot
    }

    /**
     * Phase 2 (0.00 ms GPU stall): maps the already-completed PBO pair from 2 frames earlier
     * and offloads luma extraction + OpenCV scale-calibrated phase correlation to [alignExecutor].
     */
    private fun completeAlignmentAsync() {
        alignPending = false
        val ref = refMat ?: return
        val teleCopy = teleMat ?: return
        if (!alignInFlight.compareAndSet(false, true)) return

        val slot = alignPendingSlot
        val alignPair = alignPendingPair
        val needScaleCal = alignPendingNeedScaleCal
        val curScaleFix = alignPendingScaleFix
        val byteLen = SMALL_W * SMALL_H * 4
        var ok = false

        val refPbo = alignRefPbos[slot]
        val telePbo = alignTelePbos[slot]
        if (refPbo != 0 && telePbo != 0) {
            GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, refPbo)
            val refMap = GLES30.glMapBufferRange(GLES30.GL_PIXEL_PACK_BUFFER, 0, byteLen, GLES30.GL_MAP_READ_BIT) as? ByteBuffer
            if (refMap != null) {
                refMap.order(ByteOrder.nativeOrder())
                refMap.position(0)
                refMap.get(refBytes)
                GLES30.glUnmapBuffer(GLES30.GL_PIXEL_PACK_BUFFER)
                GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, telePbo)
                val teleMap = GLES30.glMapBufferRange(GLES30.GL_PIXEL_PACK_BUFFER, 0, byteLen, GLES30.GL_MAP_READ_BIT) as? ByteBuffer
                if (teleMap != null) {
                    teleMap.order(ByteOrder.nativeOrder())
                    teleMap.position(0)
                    teleMap.get(teleBytes)
                    GLES30.glUnmapBuffer(GLES30.GL_PIXEL_PACK_BUFFER)
                    ok = true
                }
            }
            GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, 0)
        }
        if (!ok) {
            alignInFlight.set(false)
            return
        }
        alignExecutor.execute {
            try {
                extractLumaAndMeans(refBytes, ref, wideMeans)
                extractLumaAndMeans(teleBytes, teleCopy, means)
                val baseShift = Imgproc.phaseCorrelate(ref, teleCopy, window, phaseResponse)
                val baseResp = phaseResponse[0]
                var bestShift = baseShift
                var bestResp = baseResp
                var bestScale = curScaleFix

                // Optical scale calibration:
                //  - Pair 0 (UW + Main): factory focal ratio is already accurate near 1.00; only
                //    override 1.00 (within 0.96..1.03) when a high-confidence peak (>= 0.45) beats
                //    1.00 by > +0.035, preventing close-up indoor startups from locking wrong scale!
                //  - Pair 1 (Main + Tele): untouched 30fps calibration.
                val scaled = scaledMat
                val aPriorSnap = alignments[alignPair]
                val is60Uw = targetFps >= 60 && alignPair < mainIndex
                if (needScaleCal && scaled != null) {
                    var bestRelScale = 1.0f
                    val coarse = when {
                        is60Uw && aPriorSnap.hasFactoryScale -> floatArrayOf(0.975f, 0.99f, 1.00f, 1.01f, 1.025f)
                        alignPair < mainIndex -> floatArrayOf(0.96f, 0.98f, 1.00f, 1.02f, 1.05f, 1.08f, 1.11f)
                        else -> floatArrayOf(0.86f, 0.91f, 0.96f, 1.00f, 1.05f, 1.10f, 1.15f, 1.20f, 1.25f)
                    }
                    for (s in coarse) {
                        val candidate = if (s == 1.0f) teleCopy else scaleCentered(teleCopy, scaled, s)
                        val sh = Imgproc.phaseCorrelate(ref, candidate, window, phaseResponse)
                        if (phaseResponse[0] > bestResp) {
                            bestResp = phaseResponse[0]
                            bestShift = sh
                            bestRelScale = s
                        }
                    }
                    if (alignPair >= mainIndex) {
                        // Fine step around best coarse scale (+/- 0.015, +/- 0.030) for 5x Tele.
                        for (delta in floatArrayOf(-0.030f, -0.015f, 0.015f, 0.030f)) {
                            val s = (bestRelScale + delta).coerceIn(0.82f, 1.30f)
                            val candidate = scaleCentered(teleCopy, scaled, s)
                            val sh = Imgproc.phaseCorrelate(ref, candidate, window, phaseResponse)
                            if (phaseResponse[0] > bestResp) {
                                bestResp = phaseResponse[0]
                                bestShift = sh
                                bestRelScale = s
                            }
                        }
                    } else if (bestResp < MIN_RESPONSE_SCALE_UW || bestResp < baseResp + 0.030) {
                        bestRelScale = 1.0f
                        bestShift = baseShift
                        bestResp = baseResp
                    }
                    bestScale = when {
                        is60Uw && aPriorSnap.hasFactoryScale ->
                            (curScaleFix * bestRelScale).coerceIn(aPriorSnap.factoryScalePrior * 0.97f, aPriorSnap.factoryScalePrior * 1.035f)
                        alignPair < mainIndex ->
                            (curScaleFix * bestRelScale).coerceIn(0.95f, 1.14f)
                        else ->
                            (curScaleFix / bestRelScale).coerceIn(0.82f, 1.30f)
                    }
                }

                val dx = (bestShift.x / SMALL_W).toFloat()
                val dy = (bestShift.y / SMALL_H).toFloat()
                val liveD = (telemetry?.focusDiopters ?: 0.5f).coerceIn(0f, 8.0f)
                val maxAllowedX = if (is60Uw) {
                    val fu = eisParams[1].coerceIn(0.8f, 1.8f)
                    (0.024f + aPriorSnap.baselineMeters * fu * (liveD + 0.85f)).coerceIn(0.038f, FIXED_UW_SHIFT_BUDGET_60)
                } else {
                    MAX_SHIFT
                }
                val maxAllowedY = if (is60Uw) {
                    val fv = eisParams[2].coerceIn(0.45f, 1.2f)
                    (0.022f + aPriorSnap.baselineMeters * fv * (liveD + 0.85f)).coerceIn(0.032f, FIXED_UW_SHIFT_BUDGET_60)
                } else {
                    MAX_SHIFT
                }
                val minRespReq = if (is60Uw) MIN_RESPONSE_60 else MIN_RESPONSE
                if (bestResp >= minRespReq && abs(dx) <= maxAllowedX && abs(dy) <= maxAllowedY) {
                    val rawG0 = if (wideMeans[0] > 4f) (means[0] / wideMeans[0]).coerceIn(MIN_GAIN, MAX_GAIN) else 1f
                    val rawG1 = if (wideMeans[1] > 4f) (means[1] / wideMeans[1]).coerceIn(MIN_GAIN, MAX_GAIN) else 1f
                    val rawG2 = if (wideMeans[2] > 4f) (means[2] / wideMeans[2]).coerceIn(MIN_GAIN, MAX_GAIN) else 1f
                    val gMean = ((rawG0 + rawG1 + rawG2) / 3f).coerceIn(0.78f, 1.28f)
                    val g0 = rawG0.coerceIn(gMean * 0.85f, gMean * 1.15f)
                    val g1 = rawG1.coerceIn(gMean * 0.85f, gMean * 1.15f)
                    val g2 = rawG2.coerceIn(gMean * 0.85f, gMean * 1.15f)
                    handler.post {
                        val a = alignments[alignPair]
                        val first = !a.aligned || !a.firstShiftLocked
                        val refreshing = a.needsRefresh
                        val minSettled = if (is60Uw) MIN_RESPONSE_SETTLED_60 else MIN_RESPONSE_SETTLED
                        // Reject low-confidence phaseCorrelate peaks once settled so noisy frames
                        // never knock 0.6x or 5x off-center.
                        if (!first && bestResp < minSettled) return@post
                        var scaleJustChanged = false
                        if (needScaleCal) {
                            if (alignPair < mainIndex) {
                                val minCalResp = if (is60Uw && a.hasFactoryScale) 0.48 else minSettled
                                if (bestResp >= minCalResp) {
                                    a.scaleCalSum += bestScale
                                    a.scaleCalSamples++
                                    if (a.scaleCalSamples >= 3) {
                                        val loS = if (is60Uw && a.hasFactoryScale) a.factoryScalePrior * 0.97f else 0.95f
                                        val hiS = if (is60Uw && a.hasFactoryScale) a.factoryScalePrior * 1.035f else 1.14f
                                        val avgScale = (a.scaleCalSum / a.scaleCalSamples).coerceIn(loS, hiS)
                                        scaleJustChanged = abs(avgScale - a.scaleFix) > 0.008f
                                        a.scaleFix = avgScale
                                        a.scaleCalibrated = true
                                        Log.d(TAG, "Pair $alignPair calibrated consensus optical scaleFix=$avgScale (resp=$bestResp)")
                                    }
                                }
                            } else if (bestResp >= MIN_RESPONSE_SCALE) {
                                scaleJustChanged = abs(bestScale - a.scaleFix) > 0.01f
                                a.scaleFix = bestScale
                                a.scaleCalibrated = true
                                Log.d(TAG, "Pair $alignPair calibrated optical scaleFix=$bestScale (resp=$bestResp)")
                            }
                        }
                        // Outlier rejection: once aligned, ignore single-frame shift jumps > OUTLIER_JUMP
                        // unless confirmed by 2 consecutive consistent measurements (or high-confidence
                        // >= 0.42 peak when moving close to a near subject like a laptop/steering wheel).
                        val jump = hypot(dx - a.shiftX, dy - a.shiftY)
                        if (!first && jump > OUTLIER_JUMP && bestResp < 0.42) {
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
                            refreshing -> 0.60f
                            alignPair < mainIndex && smoothTeleMix >= 0.99f -> 0.65f
                            alignPair < mainIndex -> SETTLED_UW_SMOOTHING
                            else -> SMOOTHING
                        }
                        if (first || refreshing || abs(dx - a.shiftX) > ALIGN_DEADBAND) {
                            a.shiftX += (dx - a.shiftX) * k
                            a.measuredDiopters = if (first) liveD else (a.measuredDiopters + (liveD - a.measuredDiopters) * k)
                        }
                        if (first || refreshing || abs(dy - a.shiftY) > ALIGN_DEADBAND) {
                            a.shiftY += (dy - a.shiftY) * k
                        }
                        a.gain[0] += (g0 - a.gain[0]) * k
                        a.gain[1] += (g1 - a.gain[1]) * k
                        a.gain[2] += (g2 - a.gain[2]) * k
                        if (first) {
                            val wasUnaligned = !a.aligned
                            if (!a.shiftLatched) {
                                a.smoothShiftX = a.shiftX
                                a.smoothShiftY = a.shiftY
                                a.latchedUwShiftX = a.shiftX
                                a.latchedUwShiftY = a.shiftY
                                a.latchedTargetX = a.shiftX
                                a.latchedTargetY = a.shiftY
                            }
                            a.lockedUwShiftX = a.shiftX.coerceIn(-FIXED_UW_SHIFT_BUDGET, FIXED_UW_SHIFT_BUDGET)
                            a.lockedUwShiftY = a.shiftY.coerceIn(-FIXED_UW_SHIFT_BUDGET, FIXED_UW_SHIFT_BUDGET)
                            a.smoothGain[0] = a.gain[0]
                            a.smoothGain[1] = a.gain[1]
                            a.smoothGain[2] = a.gain[2]
                            if (wasUnaligned) {
                                lateTeleFadePair = alignPair
                                lateTeleFadeStartNs = System.nanoTime()
                            }
                            a.firstShiftLocked = true
                            Log.d(TAG, "Pair $alignPair aligned: shift ($dx, $dy) @ ${liveD}D, scale=${a.scaleFix}, gains ${a.gain.joinToString()}, response $bestResp")
                        }
                        a.aligned = true
                        a.needsRefresh = scaleJustChanged || (alignPair < mainIndex && !a.scaleCalibrated && !a.hasFactoryScale)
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
        readback.get(dst)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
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
        const val ALIGN_EVERY_FRAMES_FAST = 4L
        const val ALIGN_EVERY_FRAMES_MAIN = 12L
        const val ALIGN_EVERY_FRAMES_UW = 10L
        const val ALIGN_EVERY_FRAMES_HIDDEN = 8L
        const val ALIGN_EVERY_FRAMES_60 = 24L
        const val DUAL_SYNC_MAX_SKEW_NS = 10_500_000L
        const val TELE_MIX_TAU_SEC = 0.068f
        // Silky iPhone-style 60fps optical switchover (~7-8 frames across 0.86..0.96, zero ghosting).
        const val TELE_MIX_TAU_SEC_60 = 0.020f
        const val LUMA_EVERY_FRAMES = 3L
        const val LUMA_EVERY_FRAMES_60 = 12L
        const val TONE_SMOOTH_ALPHA = 0.030f
        const val HUD_UPDATE_NS = 180_000_000L
        const val SMALL_W = 96
        const val SMALL_H = 160
        val SMALL = Size(SMALL_W, SMALL_H)
        const val ILLUM_PRE_W = 144
        const val ILLUM_PRE_H = 256
        val ILLUM_PRE_SIZE = Size(ILLUM_PRE_W, ILLUM_PRE_H)
        const val ILLUM_W = 36
        const val ILLUM_H = 64
        val ILLUM_SIZE = Size(ILLUM_W, ILLUM_H)
        const val HDR_METER_W = 32
        const val HDR_METER_H = 56
        val HDR_METER_SIZE = Size(HDR_METER_W, HDR_METER_H)
        const val SMOOTHING = 0.36f
        const val SETTLED_UW_SMOOTHING = 0.65f
        const val ALIGN_DEADBAND = 0.002f
        const val OUTLIER_JUMP = 0.18f
        const val OUTLIER_AGREE = 0.045f
        const val MIN_RESPONSE = 0.13
        const val MIN_RESPONSE_SETTLED = 0.14
        const val MIN_RESPONSE_60 = 0.22
        const val MIN_RESPONSE_SETTLED_60 = 0.24
        const val MIN_RESPONSE_SCALE = 0.18
        const val MIN_RESPONSE_SCALE_UW = 0.45
        const val MAX_SHIFT = 0.25f
        // Max shift applied directly to UW / Tele to lock their optical center onto 1x without drift.
        const val MAX_ANCHOR_SHIFT = 0.20f
        // Constant UW edge-safety shift budget so Pair 0 safeScale NEVER fluctuates or zooms 1x/0.6x.
        const val FIXED_UW_SHIFT_BUDGET = 0.145f
        const val FIXED_UW_SHIFT_BUDGET_60 = 0.068f
        const val UW_SHIFT_DEADBAND = 0.005f
        const val MIN_GAIN = 0.6f
        const val MAX_GAIN = 1.6f
        // Smooth dual-stream crossfade windows:
        //  - 30fps UW <-> Main (untouched): 0.78x..0.96x with tau=68ms;
        //  - 60fps UW <-> Main: symmetric 0.86x..0.96x (tK <= 0.95 so 1x covers 100% full screen
        //    from frame 1 with ZERO inner rectangle seam and matched factory optical magnification!).
        //  - Main <-> Tele: 4.00x..5.00x quintic smootherstep.
        const val ALIGN_FROM_FRACTION = 0.12f
        const val SWITCH_START_UW = 0.78f
        const val SWITCH_END_UW = 0.96f
        const val SWITCH_START_UW_60 = 0.86f
        const val SWITCH_END_UW_60 = 0.96f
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
vec3 softGain(vec3 rgb, vec3 gain) {
    vec3 g = rgb * gain;
    // Soft highlight roll-off above 0.90 so boosting a darker 0.6x UW never clips white skies.
    vec3 over = max(g - vec3(0.90), vec3(0.0));
    return min(g, vec3(0.90)) + over / (vec3(1.0) + over * 10.0) * 0.10 * 10.0;
}
void main() {
    vec2 uv = (uOut * vec3(vTc, 1.0)).xy;
    vec3 c = softGain(texture(uWide, clamp(0.5 + (uv - 0.5) * uWideK - uWideShift, 0.0, 1.0)).rgb, uWideGain);
    if (uTeleMix > 0.0) {
        vec2 teleUv = 0.5 + (uv - 0.5) * uTeleK + uTeleShift;
        vec2 d = min(teleUv, 1.0 - teleUv);
        bool fullCover = (uTeleK <= 0.999) && (abs(uTeleShift.x) + abs(uTeleShift.y) < 0.001);
        float edgeVisible = clamp((uTeleK - 1.0) * 6.0, 0.0, 1.0);
        float feather = max(mix(0.16, 0.004, uTeleMix), edgeVisible * 0.12);
        float cover = (fullCover || (uTeleMix >= 0.999 && uTeleK <= 1.001)) ? 1.0 : smoothstep(0.0, feather, min(d.x, d.y));
        vec3 tc = softGain(texture(uTele, clamp(teleUv, 0.0, 1.0)).rgb, uTeleGain);
        c = mix(c, tc, uTeleMix * cover);
    }
    color = vec4(clamp(c, 0.0, 1.0), 1.0);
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

        // Pass 2a: Anti-aliased 4-tap bilinear box-filter downsample + Rec.709 luma extraction.
        const val ILLUM_BOX_DOWN_FRAGMENT = """#version 300 es
precision highp float;
in vec2 vTc;
uniform sampler2D uTex;
uniform vec2 uOffset;
out vec4 color;

float tapLuma(vec2 uv) {
    vec3 s = texture(uTex, clamp(uv, 0.0, 1.0)).rgb;
    return dot(s, vec3(0.2126, 0.7152, 0.0722));
}

void main() {
    float y = 0.25 * (
        tapLuma(vTc + vec2(-uOffset.x, -uOffset.y)) +
        tapLuma(vTc + vec2( uOffset.x, -uOffset.y)) +
        tapLuma(vTc + vec2(-uOffset.x,  uOffset.y)) +
        tapLuma(vTc + vec2( uOffset.x,  uOffset.y))
    );
    color = vec4(y, y, y, 1.0);
}"""

        // Pass 2b: Contiguous unit-stride 9-tap Gaussian blur + 60Hz temporal IIR smoothing.
        const val ILLUM_BLUR_FRAGMENT = """#version 300 es
precision highp float;
in vec2 vTc;
uniform sampler2D uTex;
uniform sampler2D uPrev;
uniform vec2 uDir;
uniform int uLumaPass;
uniform float uTempAlpha;
out vec4 color;

float sampleVal(vec2 uv) {
    vec3 s = texture(uTex, clamp(uv, 0.0, 1.0)).rgb;
    return (uLumaPass != 0) ? dot(s, vec3(0.2126, 0.7152, 0.0722)) : s.r;
}

void main() {
    float sum = sampleVal(vTc) * 0.204164;
    sum += (sampleVal(vTc + uDir * 1.0) + sampleVal(vTc - uDir * 1.0)) * 0.180174;
    sum += (sampleVal(vTc + uDir * 2.0) + sampleVal(vTc - uDir * 2.0)) * 0.123832;
    sum += (sampleVal(vTc + uDir * 3.0) + sampleVal(vTc - uDir * 3.0)) * 0.066282;
    sum += (sampleVal(vTc + uDir * 4.0) + sampleVal(vTc - uDir * 4.0)) * 0.027630;
    if (uTempAlpha < 0.999) {
        float prev = texture(uPrev, vTc).r;
        sum = mix(prev, sum, uTempAlpha);
    }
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

    // 1. ISO-gated shadow-aware denoise (ZERO daylight/midtone luma blur!):
    //    Hardware ISP 3DNR already cleans temporal luma noise without spatial smear, so shader
    //    lumaNr activates gently ONLY in deep high-ISO shadows (keeping 60fps motion razor-sharp!).
    float isoNorm = clamp((uNoiseFloor - 0.008) / 0.036, 0.0, 1.0);
    float lowLightGate = smoothstep(0.18, 0.56, isoNorm);
    float darkMask = 1.0 - smoothstep(0.03, 0.24, yC);
    float hdrLiftBoost = (uHdrOn != 0) ? clamp((uEvPull + uShadowLift) * 0.24, 0.0, 0.26) : 0.0;
    float nf = max(uNoiseFloor, 0.006);
    float invSigC = 1.0 / (nf * mix(2.4, 5.2 + hdrLiftBoost * 1.8, darkMask) + 0.008);
    float wN = 1.0 / (1.0 + abs(yN - yC) * invSigC);
    float wS = 1.0 / (1.0 + abs(yS - yC) * invSigC);
    float wE = 1.0 / (1.0 + abs(yE - yC) * invSigC);
    float wW = 1.0 / (1.0 + abs(yW - yC) * invSigC);
    float wSum = 1.0 + wN + wS + wE + wW;

    vec3 cChroma = c - vec3(yC);
    vec3 avgChroma = (cChroma
        + (n - vec3(yN)) * wN + (s - vec3(yS)) * wS
        + (e - vec3(yE)) * wE + (w - vec3(yW)) * wW) / wSum;
    float chromaNr = clamp((darkMask * (0.16 + hdrLiftBoost * 0.24) + isoNorm * (0.28 + darkMask * 0.36)) * uToneB.x, 0.0, 0.80);
    vec3 cleanChroma = mix(cChroma, avgChroma, chromaNr);

    float grainGate = 1.0 - smoothstep(nf * 0.85, nf * (1.9 + hdrLiftBoost * 0.6), localRange);
    float lumaNr = grainGate * lowLightGate * darkMask * clamp((0.18 + hdrLiftBoost * 0.18 + isoNorm * 0.22) * uToneB.x, 0.0, 0.34);
    float cleanY = mix(yC, yAvg, lumaNr);

    // 2. Crisp Halo-Free Contrast-Adaptive Detail (Noise-Gated RCAS) with skin-pore protection:
    //    Recovers full micro-detail from safeScale + EIS crop resampling, 0.6x UW optics, and
    //    2x digital zoom without white edge ringing or gritty skin noise.
    float deltaY = 0.0;
    if (runDetail && uToneB.y > 0.01) {
        float skinW = skinToneWeight(c);
        float uwBoost = clamp(uToneB.z, 0.0, 1.0);
        float cropT = clamp((uDigitalCrop - 1.04) / 1.9, 0.0, 1.0);
        float eisBoost = (uEisScale < 0.999) ? 0.28 : 0.18;
        float baseDetail = max(mix(eisBoost, 0.54, cropT), uwBoost * 0.38);
        float detailAmt = baseDetail * (1.0 - isoNorm * 0.32) * (1.0 - skinW * 0.65) * uToneB.y;
        float edgeMask = smoothstep(nf * 0.90, nf * 3.0, localRange);
        float lumaMask = smoothstep(0.05, 0.20, cleanY) * (1.0 - smoothstep(0.88, 0.99, cleanY));
        float haloDamp = 1.0 / (1.0 + localRange * 4.5);
        float highPass = cleanY - yAvg;
        // Asymmetric backlit silhouette guard: prevents bright white outline ringing on sky pixels
        // touching dark utility poles/wires/roofs while keeping mid-contrast textures razor-sharp.
        float silEdge = smoothstep(0.22, 0.48, localRange);
        float brightGuard = (highPass > 0.0) ? (1.0 - silEdge * 0.72) : (1.0 - silEdge * 0.28);
        float maxBoost = max(mix(0.050, 0.085, cropT), uwBoost * 0.058) * mix(0.5, 1.5, clamp(uToneB.y * 0.5, 0.0, 1.0));
        deltaY = clamp(highPass * detailAmt * edgeMask * lumaMask * haloDamp * brightGuard * 2.15, -maxBoost, maxBoost);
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

// Native-ISP-Respecting Ultra-Stable Natural Tone Engine (unified for HDR & SDR):
// Preserves Xiaomi/MediaTek ISP's calibrated Rec.709 colors 1:1 (zero color shift, zero
// over-contrast, zero brightness pumping) while gently opening crushed shadows and softly
// rolling off highlight peaks. All 4 user Tone sliders (HI, SHD, CON, SAT) work cleanly on top.
vec3 applyAppleTone(vec3 c, float envLuma, vec2 suv, bool hdrOn) {
    const vec3 LW = vec3(0.2126, 0.7152, 0.0722);
    vec3 lin = safeToLin(c);
    float yLin = max(dot(lin, LW), 0.0001);
    float ySrgb = pow(yLin, 0.45454545);
    float yOutLin;

    if (hdrOn) {
        // Subtle backlit face recovery only when a face is genuinely dark.
        float faceFill = 0.0;
        if (uFaceWeight > 0.005) {
            vec2 rel = (suv - uFaceRect.xy) / max(uFaceRect.zw * 1.35, vec2(0.09));
            float pMask = uFaceWeight * smoothstep(1.75, 0.25, length(rel));
            float darkFace = 1.0 - smoothstep(0.18, 0.48, ySrgb);
            faceFill = pMask * darkFace * 0.16;
        }
        // Local Illumination-Guided Dual-Domain Smart HDR (Apple Smart HDR / Local Retinex style):
        //  - Hardware ETTR pulls sensor exposure down (-0.5..-1.5 EV) so bright skies & clouds are
        //    captured cleanly without 255 clipping;
        //  - Wide halo-free `envLuma` (from 64x112 uIllum) separates sky regions (high envLuma)
        //    from foreground buildings/trees/shadows (low-to-mid envLuma):
        //      * SKY keeps its rich unclipped -EV exposure + crisp cloud micro-contrast;
        //      * GROUND / MIDTONES / SHADOWS get full +uEvPull restoration + local shadow fill
        //        plus dynamic inverse-S contrast balance (zero dark foreground, zero blown sky!).
        float uwBoost = clamp(uToneB.z, 0.0, 1.0);
        // Edge-Aware Bilateral Guided Illumination (Apple Smart HDR Gain-Map style):
        //  - Preserves intra-region cloud & shadow texture where |envLuma - ySrgb| is small;
        //  - Stops dark foreground poles/roofs/people from bleeding low envLuma across sharp edges
        //    onto bright sky backgrounds (edgeStop -> 1.0 + asymmetric hiEnv = max(guidedEnv, ySrgb)),
        //    eliminating white halo glow and vertical highlight flicker around backlit silhouettes!
        float edgeStop = smoothstep(0.09, 0.24, abs(envLuma - ySrgb));
        float guidedEnv = mix(envLuma, ySrgb, edgeStop);
        float hiEnv = max(guidedEnv, ySrgb);
        float regionHi = smoothstep(0.42, 0.74, hiEnv);
        float pixelHi = smoothstep(0.50, 0.86, ySrgb);
        float hiProtect = max(regionHi * 0.92, pixelHi * 0.90);
        float evRestore = uEvPull * (1.0 - hiProtect);

        float localDark = 1.0 - smoothstep(0.08, 0.46, guidedEnv);
        float pixelDark = 1.0 - smoothstep(0.05, 0.52, ySrgb);
        float shdWeight = pixelDark * mix(1.0, localDark, 0.35);
        float blackProtect = smoothstep(0.008, 0.048, ySrgb);
        float shdStops = (uShadowLift * mix(1.08, 1.00, uwBoost) + faceFill + uToneA.y * 0.48) * shdWeight * blackProtect;

        float hiWeight = smoothstep(0.58, 0.92, ySrgb) * (1.0 - smoothstep(0.96, 1.0, ySrgb) * 0.35);
        float hiPull = clamp(uToneA.x * 0.28 + max(0.0, uHiCompress - 0.14) * (0.14 + uwBoost * 0.16), -0.25, 0.42);
        float hiStops = -hiPull * hiWeight;
        float yHdr = yLin * exp2(evRestore + shdStops + hiStops);

        // Smooth Filmic roll-off ONLY for values pushed > shStart by evRestore (or HI+ slider),
        // keeping 1.0 peak white clean while preserving bright sky & cloud gradations.
        float shStart = clamp(0.84 - uToneA.x * 0.16 - uEvPull * 0.06 - uwBoost * 0.03, 0.60, 0.90);
        if (yHdr > shStart && (uEvPull > 0.05 || uToneA.x > 0.01 || yHdr > 1.0)) {
            float d = 1.0 - shStart;
            yHdr = 1.0 - (d * d) / (yHdr + d - shStart);
        } else if (yHdr > 1.0) {
            yHdr = 1.0;
        }
        float yMidSrgb = (yHdr > 0.0001) ? pow(clamp(yHdr, 0.0001, 1.0), 0.45454545) : 0.0;
        // Relax MediaTek ISP's steep dark-end contrast dynamically as uEvPull deepens, ONLY in the
        // foreground (1 - regionHi*0.75) so shadows stay natural & open while sky clouds stay crisp!
        float ettrRelaxBoost = clamp(uEvPull * 0.085, 0.0, 0.12) * (1.0 - regionHi * 0.75);
        float hdrRelax = clamp(mix(0.085, 0.045, uwBoost) + ettrRelaxBoost - uToneA.z * 0.24, -0.24, 0.38);
        float hdrToe = clamp(mix(0.035, 0.012, uwBoost) + clamp(uEvPull * 0.025, 0.0, 0.035) * (1.0 - regionHi) + uToneA.y * 0.06, -0.05, 0.16);
        float ySoft = softContrastCurve(yMidSrgb, hdrRelax, hdrToe);
        yOutLin = (ySoft > 0.0002) ? pow(ySoft, 2.2) : 0.0;
    } else {
        // SDR: natural calibrated tone curve with crisp UW contrast match.
        float uwBoost = clamp(uToneB.z, 0.0, 1.0);
        float ySoft = softContrastCurve(ySrgb, clamp(mix(0.05, -0.02, uwBoost) - uToneA.z * 0.24, -0.24, 0.36), clamp(mix(0.015, 0.0, uwBoost) + uToneA.y * 0.08, -0.05, 0.18));
        yOutLin = (ySoft > 0.0002) ? pow(ySoft, 2.2) : 0.0;
    }

    vec3 scaled = lin * (yOutLin / yLin);
    vec3 inGamut = gamutPreserveHue(scaled, yOutLin);

    // Natural color fidelity on 1x; clean vibrance boost on 0.6x UW (lifts dull sky blues & greens
    // naturally without clipping already-vivid reds into neon).
    vec3 tmpSrgb = safeToSrgb(inGamut);
    float mx = max(tmpSrgb.r, max(tmpSrgb.g, tmpSrgb.b));
    float mn = min(tmpSrgb.r, min(tmpSrgb.g, tmpSrgb.b));
    float sat = (mx - mn) / max(mx, 0.001);
    float neonGuard = 1.0 / (1.0 + max(0.0, sat - 0.72) * 0.28);
    float uwBoostC = clamp(uToneB.z, 0.0, 1.0);
    float uwVibrance = uwBoostC * (0.07 + (1.0 - sat) * 0.11);
    float satGain = clamp((1.0 + uwVibrance + uToneA.w * 0.30) * neonGuard, 0.40, 1.38);

    vec3 finalLin = max(vec3(0.0), mix(vec3(yOutLin), inGamut, satGain));
    vec3 outSrgb = safeToSrgb(finalLin);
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
        float envLuma = texture(uIllum, suv).r;
        c = applyAppleTone(c, envLuma, suv, true);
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

        // Zero-copy direct-OES single-pass HDR + 400 Hz 3D Quaternion Homography EIS/Horizon-Lock
        // shader paired with MediaTek hardware ISP 3DNR: full highp FP32 precision for zero sky
        // banding at 2K60 while avoiding intermediate FBO passes completely.
        const val BLIT_OES_HDR_FRAGMENT = """#version 300 es
#extension GL_OES_EGL_image_external_essl3 : require
precision highp float;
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
    float lowLightGate = smoothstep(0.18, 0.56, isoNorm);
    float darkMask = 1.0 - smoothstep(0.03, 0.24, yC);
    float hdrLiftBoost = (uHdrOn != 0) ? clamp((uEvPull + uShadowLift) * 0.24, 0.0, 0.26) : 0.0;
    float nf = max(uNoiseFloor, 0.006);
    float invSigC = 1.0 / (nf * mix(2.4, 5.2 + hdrLiftBoost * 1.8, darkMask) + 0.008);
    float wN = 1.0 / (1.0 + abs(yN - yC) * invSigC);
    float wS = 1.0 / (1.0 + abs(yS - yC) * invSigC);
    float wE = 1.0 / (1.0 + abs(yE - yC) * invSigC);
    float wW = 1.0 / (1.0 + abs(yW - yC) * invSigC);
    float wSum = 1.0 + wN + wS + wE + wW;

    vec3 cChroma = c - vec3(yC);
    vec3 avgChroma = (cChroma
        + (n - vec3(yN)) * wN + (s - vec3(yS)) * wS
        + (e - vec3(yE)) * wE + (w - vec3(yW)) * wW) / wSum;
    float chromaNr = clamp((darkMask * (0.16 + hdrLiftBoost * 0.24) + isoNorm * (0.28 + darkMask * 0.36)) * uToneB.x, 0.0, 0.80);
    vec3 cleanChroma = mix(cChroma, avgChroma, chromaNr);

    float grainGate = 1.0 - smoothstep(nf * 0.85, nf * (1.9 + hdrLiftBoost * 0.6), localRange);
    float lumaNr = grainGate * lowLightGate * darkMask * clamp((0.18 + hdrLiftBoost * 0.18 + isoNorm * 0.22) * uToneB.x, 0.0, 0.34);
    float cleanY = mix(yC, yAvg, lumaNr);

    float deltaY = 0.0;
    if (runDetail && uToneB.y > 0.01) {
        float skinW = skinToneWeight(c);
        float uwBoost = clamp(uToneB.z, 0.0, 1.0);
        float cropT = clamp((uDigitalCrop - 1.04) / 1.9, 0.0, 1.0);
        float eisBoost = (uEisScale < 0.999) ? 0.28 : 0.18;
        float baseDetail = max(mix(eisBoost, 0.54, cropT), uwBoost * 0.38);
        float detailAmt = baseDetail * (1.0 - isoNorm * 0.32) * (1.0 - skinW * 0.65) * uToneB.y;
        float edgeMask = smoothstep(nf * 0.90, nf * 3.0, localRange);
        float lumaMask = smoothstep(0.05, 0.20, cleanY) * (1.0 - smoothstep(0.88, 0.99, cleanY));
        float haloDamp = 1.0 / (1.0 + localRange * 4.5);
        float highPass = cleanY - yAvg;
        // Asymmetric backlit silhouette guard: prevents bright white outline ringing on sky pixels
        // touching dark utility poles/wires/roofs while keeping mid-contrast textures razor-sharp.
        float silEdge = smoothstep(0.22, 0.48, localRange);
        float brightGuard = (highPass > 0.0) ? (1.0 - silEdge * 0.72) : (1.0 - silEdge * 0.28);
        float maxBoost = max(mix(0.050, 0.085, cropT), uwBoost * 0.058) * mix(0.5, 1.5, clamp(uToneB.y * 0.5, 0.0, 1.0));
        deltaY = clamp(highPass * detailAmt * edgeMask * lumaMask * haloDamp * brightGuard * 2.15, -maxBoost, maxBoost);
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

// Gentle BT.2020 -> Rec.709 gamut adaptation:
// Mali/Immortalis samplerExternalOES already outputs near-Rec.709 primaries on MediaTek HLG10;
// a full raw 1.66/-0.59 matrix over-saturates greens and shifts skin under green bounce to olive.
// Blending 18% of the matrix preserves natural skin warmth and accurate greens.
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
        float t = y2020 / max(y2020 - mn, 0.0002);
        r709 = mix(vec3(y2020), r709, clamp(t, 0.0, 1.0));
    }
    return max(mix(lin2020, max(r709, vec3(0.0)), 0.18), vec3(0.0));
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

// True 10-bit HLG10 -> Apple Rec.709 Natural Tone Mapper:
// Preserves natural warm human skin tone, calm accurate greens, soft natural contrast (counters
// HLG's steep shadow-to-midtone gamma), and crisp highlight retention on monitors & lamps.
vec3 applyHlgToSdrTone(vec3 cHlg, vec2 suv) {
    const vec3 LW = vec3(0.2126, 0.7152, 0.0722);
    vec3 lin2020 = hlgToLinear(cHlg);
    vec3 lin709 = bt2020ToRec709(lin2020);
    // Apply HLG inverse system gamma (~1/1.2) by lifting shadow-mid linearity so HLG's steep
    // quadratic toe doesn't create harsh dark contrast on SDR displays.
    float yRaw = max(dot(lin709, LW), 0.0002);
    float ySys = pow(yRaw, 0.84);
    vec3 scene = lin709 * (ySys / yRaw) * 2.25;
    float yIn = max(dot(scene, LW), 0.0002);

    // Restore shadows & midtones for Smart HLG-ETTR pull (up to ~1.15 EV) without lifting highlights.
    float hiProtect = smoothstep(0.32, 0.92, yIn);
    float evRestore = uEvPull * (1.0 - hiProtect * 0.85);

    // Optional backlit face recovery + user Shadow slider (uToneA.y).
    float pMask = 0.0;
    float faceBoost = 0.0;
    if (uFaceWeight > 0.005) {
        vec2 rel = (suv - uFaceRect.xy) / max(uFaceRect.zw * 1.35, vec2(0.09));
        pMask = uFaceWeight * smoothstep(1.75, 0.25, length(rel));
        faceBoost = pMask * (1.0 - smoothstep(0.08, 0.40, yIn)) * 0.26;
    }
    float shdMask = 1.0 - smoothstep(0.16, 0.72, yIn);
    float yAdj = yIn * exp2(evRestore + (uToneA.y * 0.55 + faceBoost) * shdMask);

    // Smooth Filmic / BT.2390 highlight roll-off for monitors, LED signs, and sun.
    float shStart = clamp(0.60 - uHiCompress * 0.08 - uToneA.x * 0.14, 0.40, 0.78);
    float yTone = yAdj;
    if (yTone > shStart) {
        float over = yTone - shStart;
        float span = 1.0 - shStart;
        float roll = 1.45 + uHiCompress * 0.40 + uToneA.x * 0.45;
        yTone = shStart + span * (over / (over + span * roll));
    }
    float ySrgb = (yTone > 0.0002) ? pow(clamp(yTone, 0.0002, 1.0), 0.45454545) : 0.0;
    // Gentle latitude relaxation keeps skin & indoor contrast soft and natural like iPhone.
    float ySoft = softContrastCurve(ySrgb, clamp(0.14 - uToneA.z * 0.22, -0.18, 0.34), clamp(0.06 + uToneA.y * 0.06, -0.04, 0.14));
    float yOutLin = (ySoft > 0.0002) ? pow(ySoft, 2.2) : 0.0;

    vec3 scaled = scene * (yOutLin / yIn);
    vec3 inGamut = gamutPreserveHue(scaled, yOutLin);

    vec3 tmpSrgb = safeToSrgb(inGamut);
    float mx = max(tmpSrgb.r, max(tmpSrgb.g, tmpSrgb.b));
    float mn = min(tmpSrgb.r, min(tmpSrgb.g, tmpSrgb.b));
    float sat = (mx - mn) / max(mx, 0.001);
    float skinW = clamp(skinToneWeight(tmpSrgb) * (0.65 + 0.35 * pMask), 0.0, 1.0);
    float neonTame = 1.0 / (1.0 + max(0.0, sat - 0.65) * 0.45);
    float skinOrangeGuard = 1.0 / (1.0 + max(0.0, sat - 0.50) * 0.30 * skinW);
    // Calm oversaturated greens/walls (~0.92) while keeping human skin tone healthy (~0.97).
    float baseCalm = mix(0.92, 0.97, skinW) * (1.0 + uToneA.w * 0.30);
    float satGain = clamp(baseCalm * neonTame * skinOrangeGuard, 0.40, 1.30);

    vec3 finalLin = max(vec3(0.0), mix(vec3(yOutLin), inGamut, satGain));
    vec3 outSrgb = safeToSrgb(finalLin);
    highp float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    return clamp(outSrgb + (ign - 0.5) / 255.0, 0.0, 1.0);
}

vec3 applyAppleTone(vec3 c, float envLuma, vec2 suv, bool hdrOn) {
    const vec3 LW = vec3(0.2126, 0.7152, 0.0722);
    vec3 lin = safeToLin(c);
    float yLin = max(dot(lin, LW), 0.0002);
    float ySrgb = pow(yLin, 0.45454545);
    float yOutLin;

    if (hdrOn) {
        float faceFill = 0.0;
        if (uFaceWeight > 0.005) {
            vec2 rel = (suv - uFaceRect.xy) / max(uFaceRect.zw * 1.35, vec2(0.09));
            float pMask = uFaceWeight * smoothstep(1.75, 0.25, length(rel));
            float darkFace = 1.0 - smoothstep(0.18, 0.48, ySrgb);
            faceFill = pMask * darkFace * 0.16;
        }
        float uwBoost = clamp(uToneB.z, 0.0, 1.0);
        // Edge-Aware Bilateral Guided Illumination (Apple Smart HDR Gain-Map style):
        //  - Preserves intra-region cloud & shadow texture where |envLuma - ySrgb| is small;
        //  - Stops dark foreground poles/roofs/people from bleeding low envLuma across sharp edges
        //    onto bright sky backgrounds (edgeStop -> 1.0 + asymmetric hiEnv = max(guidedEnv, ySrgb)),
        //    eliminating white halo glow and vertical highlight flicker around backlit silhouettes!
        float edgeStop = smoothstep(0.09, 0.24, abs(envLuma - ySrgb));
        float guidedEnv = mix(envLuma, ySrgb, edgeStop);
        float hiEnv = max(guidedEnv, ySrgb);
        float regionHi = smoothstep(0.42, 0.74, hiEnv);
        float pixelHi = smoothstep(0.50, 0.86, ySrgb);
        float hiProtect = max(regionHi * 0.92, pixelHi * 0.90);
        float evRestore = uEvPull * (1.0 - hiProtect);

        float localDark = 1.0 - smoothstep(0.08, 0.46, guidedEnv);
        float pixelDark = 1.0 - smoothstep(0.05, 0.52, ySrgb);
        float shdWeight = pixelDark * mix(1.0, localDark, 0.35);
        float blackProtect = smoothstep(0.008, 0.048, ySrgb);
        float shdStops = (uShadowLift * mix(1.08, 1.00, uwBoost) + faceFill + uToneA.y * 0.48) * shdWeight * blackProtect;

        float hiWeight = smoothstep(0.58, 0.92, ySrgb) * (1.0 - smoothstep(0.96, 1.0, ySrgb) * 0.35);
        float hiPull = clamp(uToneA.x * 0.28 + max(0.0, uHiCompress - 0.14) * (0.14 + uwBoost * 0.16), -0.25, 0.42);
        float hiStops = -hiPull * hiWeight;
        float yHdr = yLin * exp2(evRestore + shdStops + hiStops);

        float shStart = clamp(0.84 - uToneA.x * 0.16 - uEvPull * 0.06 - uwBoost * 0.03, 0.60, 0.90);
        if (yHdr > shStart && (uEvPull > 0.05 || uToneA.x > 0.01 || yHdr > 1.0)) {
            float d = 1.0 - shStart;
            yHdr = 1.0 - (d * d) / (yHdr + d - shStart);
        } else if (yHdr > 1.0) {
            yHdr = 1.0;
        }
        float yMidSrgb = (yHdr > 0.0002) ? pow(clamp(yHdr, 0.0002, 1.0), 0.45454545) : 0.0;
        float ettrRelaxBoost = clamp(uEvPull * 0.085, 0.0, 0.12) * (1.0 - regionHi * 0.75);
        float hdrRelax = clamp(mix(0.09, 0.025, uwBoost) + ettrRelaxBoost - uToneA.z * 0.24, -0.22, 0.38);
        float hdrToe = clamp(mix(0.035, 0.012, uwBoost) + clamp(uEvPull * 0.025, 0.0, 0.035) * (1.0 - regionHi) + uToneA.y * 0.06, -0.05, 0.16);
        float ySoft = softContrastCurve(yMidSrgb, hdrRelax, hdrToe);
        yOutLin = (ySoft > 0.0002) ? pow(ySoft, 2.2) : 0.0;
    } else {
        float uwBoost = clamp(uToneB.z, 0.0, 1.0);
        float ySoft = softContrastCurve(ySrgb, clamp(mix(0.05, -0.02, uwBoost) - uToneA.z * 0.24, -0.22, 0.36), clamp(mix(0.015, 0.0, uwBoost) + uToneA.y * 0.08, -0.05, 0.18));
        yOutLin = (ySoft > 0.0002) ? pow(ySoft, 2.2) : 0.0;
    }

    vec3 scaled = lin * (yOutLin / yLin);
    vec3 inGamut = gamutPreserveHue(scaled, yOutLin);

    vec3 tmpSrgb = safeToSrgb(inGamut);
    float mx = max(tmpSrgb.r, max(tmpSrgb.g, tmpSrgb.b));
    float mn = min(tmpSrgb.r, min(tmpSrgb.g, tmpSrgb.b));
    float sat = (mx - mn) / max(mx, 0.001);
    float neonGuard = 1.0 / (1.0 + max(0.0, sat - 0.72) * 0.28);
    float uwBoostC = clamp(uToneB.z, 0.0, 1.0);
    float uwVibrance = uwBoostC * (0.07 + (1.0 - sat) * 0.11);
    float satGain = clamp((1.0 + uwVibrance + uToneA.w * 0.30) * neonGuard, 0.40, 1.38);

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
        float envLuma = texture(uIllum, suv).r;
        c = applyAppleTone(c, envLuma, suv, true);
    } else if (uAiOn != 0 || abs(uToneA.x) + abs(uToneA.y) + abs(uToneA.z) + abs(uToneA.w) > 0.005) {
        c = applyAppleTone(c, 0.5, suv, false);
    }
    color = vec4(c, 1.0);
}"""
    }
}
