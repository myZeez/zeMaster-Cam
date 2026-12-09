package com.zeez.zecam.gl

import android.graphics.SurfaceTexture
import android.opengl.EGLSurface
import android.opengl.GLES11Ext
import android.opengl.GLES30
import android.os.Handler
import android.os.HandlerThread
import android.os.Process
import android.os.SystemClock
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
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.FutureTask
import kotlin.math.abs
import kotlin.math.ln

/**
 * Single-stream GPU video pipeline designed to pair with Hardware `PREVIEW_STABILIZATION` EIS
 * across all logical lenses (`0.6x`, `1x`, `5x`) at 30 fps while making lens transitions silky:
 *
 *  - **Optical-Center Locking:** Anchors the main `1x` lens at `(0, 0)` and measures per-lens
 *    parallax offset via OpenCV `phaseCorrelate` on switch, permanently shifting auxiliary lenses
 *    (`0.6x` / `5x`) onto the exact same optical center (with border-safe scale) and gliding any
 *    close-range residual parallax seamlessly during the crossfade.
 *  - **Lead + Quintic Crossfade:** Zoom-ins onto another lens jump the HAL ahead while zooming the
 *    current frame smoothly (`beginLead`/`endLead`), then blend over `420 ms` (`smootherstep`)
 *    with `750 ms` RGB exposure & white-balance matching.
 *  - **Real-Time Local Smart HDR + 360° Horizon Lock:** Runs right inside the composite shader so
 *    both `30p` and `HDR 30p` (plus `HLOCK`) keep full Hardware EIS + smooth lens blending.
 */
class LensBlendPipeline(
    private val streamSize: Size,
    private val sensorOrientation: Int,
    private val mainPhysicalId: String? = null,
    private val telemetry: VideoTelemetry? = null,
    private val gyroStabilizer: GyroStabilizer? = null,
    private val onHdrEvRequest: ((Float) -> Unit)? = null,
) : FramePipeline {
    private val thread = HandlerThread("LensBlendGL", Process.THREAD_PRIORITY_URGENT_DISPLAY).apply { start() }
    private val handler = Handler(thread.looper)

    private class FrameInfo(val physicalId: String?, val zoom: Float?)
    // Sensor timestamp -> lens and zoom, from the capture results (camera thread).
    private val frameInfo = ConcurrentHashMap<Long, FrameInfo>()

    private lateinit var egl: EglCore
    private lateinit var inputTexture: SurfaceTexture
    private lateinit var choreographer: Choreographer
    private var oesTexture = 0

    /** Where the camera sends its frames. */
    lateinit var inputSurface: Surface
        private set

    private var previewEgl: EGLSurface? = null
    private var previewSize = Size(1, 1)
    private var encoderEgl: EGLSurface? = null

    // Upright frame buffers: recent camera frames, held crossfade frame, and lead still frame.
    private val uprightSize = if (sensorOrientation % 180 == 0) streamSize else Size(streamSize.height, streamSize.width)
    private val uprightAspect = uprightSize.width.toFloat() / uprightSize.height.coerceAtLeast(1).toFloat()
    private val ring = Array(RING) { GlTarget() }
    private val ringTimestamps = LongArray(RING)
    private val hold = GlTarget()
    private val still = GlTarget()
    private val illumA = GlTarget()
    private val illumB = GlTarget()
    private var frameCount = 0L

    // The newest frame whose capture result is in: what the picture shows.
    private var readySlot = -1
    private var readyLens: String? = null
    private var readyZoom: Float? = null

    private var blending = false
    private var blendStartNs = 0L
    private var holdZoom = 1f
    private var holdCenterX = 0f
    private var holdCenterY = 0f
    private var holdCenterScale = 1f
    private var stillZoom = 1f
    private var stillCenterX = 0f
    private var stillCenterY = 0f
    private var stillCenterScale = 1f
    private var leading = false
    private var blendFromLead = false
    private var leadArrivedNs = 0L
    private var leadLens: String? = null

    // Calibrated optical center offset per physical lens (anchored to mainPhysicalId = (0, 0)).
    private val lensCenters = HashMap<String, FloatArray>()
    private var activeCenterX = 0f
    private var activeCenterY = 0f
    private var activeCenterScale = 1f

    // Residual parallax glide (beyond what activeCenter absorbed) and RGB exposure/color matching.
    private var shiftX = 0f
    private var shiftY = 0f
    private val gain = floatArrayOf(1f, 1f, 1f)
    private var gainStartNs = 0L
    private val means = FloatArray(3)
    private val refMeans = FloatArray(3)
    private val phaseResponse = DoubleArray(1)
    private val refSmall = GlTarget()
    private val newSmall = GlTarget()
    private val readback = ByteBuffer.allocateDirect(SMALL_W * SMALL_H * 4).order(ByteOrder.nativeOrder())
    private val readbackBytes = ByteArray(SMALL_W * SMALL_H * 4)
    private val luma = FloatArray(SMALL_W * SMALL_H)
    private var refMat: Mat? = null
    private var newMat: Mat? = null
    private var window: Mat? = null

    // Output clock: timestamps of what was last drawn, for preview and encoder.
    private var lastOutNs = 0L
    private var lastOutWallNs = 0L
    private var lastEncodedNs = 0L
    private var lastCameraWallNs = 0L
    private var ticking = false

    @Volatile
    private var displayZoom: Float? = null
    @Volatile
    private var hdrEnabled = false
    private var ettrEvPull = 0f
    private var smoothEvPull = 0f
    private var smoothShadowLift = 0.34f
    private var smoothHiCompress = 0.28f
    private var toneFrameCounter = 0L

    private val eisSample = floatArrayOf(0f, 0f, 0f, 0f, 1f, 0f, 1f, 0f, 1f)

    private var copyProgram: OesCopyProgram? = null
    private var illumProgram = 0
    private var illumAPosLoc = -1
    private var illumUTexLoc = -1
    private var illumUDirLoc = -1
    private var illumULumaPassLoc = -1

    private var compositeProgram = 0
    private var aPosLoc = -1
    private var uCurLoc = -1
    private var uHoldLoc = -1
    private var uStillLoc = -1
    private var uIllumLoc = -1
    private var uMixLoc = -1
    private var uCurScaleLoc = -1
    private var uCurShiftLoc = -1
    private var uHoldKLoc = -1
    private var uHoldCenterScaleLoc = -1
    private var uHoldCenterLoc = -1
    private var uStillKLoc = -1
    private var uStillCenterScaleLoc = -1
    private var uStillCenterLoc = -1
    private var uStillOnlyLoc = -1
    private var uHoldFeatherLoc = -1
    private var uHoldShiftLoc = -1
    private var uGainLoc = -1
    private var uOutLoc = -1
    private var uHdrOnLoc = -1
    private var uEvPullLoc = -1
    private var uShadowLiftLoc = -1
    private var uHiCompressLoc = -1
    private var uRollRotLoc = -1
    private var uRollScaleLoc = -1
    private var uRollAspectLoc = -1
    private var uAiOnLoc = -1
    private var uNoiseFloorLoc = -1
    private var uTexelLoc = -1
    private var uToneALoc = -1
    private var uToneBLoc = -1
    @Volatile
    private var aiEnhanceEnabled = true
    @Volatile
    private var toneTuning: ToneTuning = ToneTuning.DEFAULT

    private val sensorMat3 = toSensorMat3(sensorOrientation)
    private val renderLayers = Layers()
    private val alignLayers = Layers()
    private val stMatrix = FloatArray(16)

    private val tick: Choreographer.FrameCallback = Choreographer.FrameCallback {
        finishLeadIfReady()
        val stalled = System.nanoTime() - lastCameraWallNs > STALL_NS
        when {
            animating() -> render(fromCamera = false, preview = true)
            encoderEgl != null && stalled -> render(fromCamera = false, preview = false)
        }
        if (animating() || encoderEgl != null) {
            choreographer.postFrameCallback(tick)
        } else {
            ticking = false
        }
    }

    /** Sets up GL and starts drawing into [preview] ([size] = its buffer size, upright). */
    fun start(preview: Surface, size: Size) = onGl {
        egl = EglCore()
        choreographer = Choreographer.getInstance()
        copyProgram = OesCopyProgram()

        illumProgram = glProgram(QUAD_VERTEX, ILLUM_BLUR_FRAGMENT)
        illumAPosLoc = GLES30.glGetAttribLocation(illumProgram, "aPos")
        illumUTexLoc = GLES30.glGetUniformLocation(illumProgram, "uTex")
        illumUDirLoc = GLES30.glGetUniformLocation(illumProgram, "uDir")
        illumULumaPassLoc = GLES30.glGetUniformLocation(illumProgram, "uLumaPass")

        compositeProgram = glProgram(QUAD_VERTEX, COMPOSITE_FRAGMENT)
        aPosLoc = GLES30.glGetAttribLocation(compositeProgram, "aPos")
        uCurLoc = GLES30.glGetUniformLocation(compositeProgram, "uCur")
        uHoldLoc = GLES30.glGetUniformLocation(compositeProgram, "uHold")
        uStillLoc = GLES30.glGetUniformLocation(compositeProgram, "uStill")
        uIllumLoc = GLES30.glGetUniformLocation(compositeProgram, "uIllum")
        uMixLoc = GLES30.glGetUniformLocation(compositeProgram, "uMix")
        uCurScaleLoc = GLES30.glGetUniformLocation(compositeProgram, "uCurScale")
        uCurShiftLoc = GLES30.glGetUniformLocation(compositeProgram, "uCurShift")
        uHoldKLoc = GLES30.glGetUniformLocation(compositeProgram, "uHoldK")
        uHoldCenterScaleLoc = GLES30.glGetUniformLocation(compositeProgram, "uHoldCenterScale")
        uHoldCenterLoc = GLES30.glGetUniformLocation(compositeProgram, "uHoldCenter")
        uStillKLoc = GLES30.glGetUniformLocation(compositeProgram, "uStillK")
        uStillCenterScaleLoc = GLES30.glGetUniformLocation(compositeProgram, "uStillCenterScale")
        uStillCenterLoc = GLES30.glGetUniformLocation(compositeProgram, "uStillCenter")
        uStillOnlyLoc = GLES30.glGetUniformLocation(compositeProgram, "uStillOnly")
        uHoldFeatherLoc = GLES30.glGetUniformLocation(compositeProgram, "uHoldFeather")
        uHoldShiftLoc = GLES30.glGetUniformLocation(compositeProgram, "uHoldShift")
        uGainLoc = GLES30.glGetUniformLocation(compositeProgram, "uGain")
        uOutLoc = GLES30.glGetUniformLocation(compositeProgram, "uOut")
        uHdrOnLoc = GLES30.glGetUniformLocation(compositeProgram, "uHdrOn")
        uEvPullLoc = GLES30.glGetUniformLocation(compositeProgram, "uEvPull")
        uShadowLiftLoc = GLES30.glGetUniformLocation(compositeProgram, "uShadowLift")
        uHiCompressLoc = GLES30.glGetUniformLocation(compositeProgram, "uHiCompress")
        uRollRotLoc = GLES30.glGetUniformLocation(compositeProgram, "uRollRot")
        uRollScaleLoc = GLES30.glGetUniformLocation(compositeProgram, "uRollScale")
        uRollAspectLoc = GLES30.glGetUniformLocation(compositeProgram, "uRollAspect")
        uAiOnLoc = GLES30.glGetUniformLocation(compositeProgram, "uAiOn")
        uNoiseFloorLoc = GLES30.glGetUniformLocation(compositeProgram, "uNoiseFloor")
        uTexelLoc = GLES30.glGetUniformLocation(compositeProgram, "uTexel")
        uToneALoc = GLES30.glGetUniformLocation(compositeProgram, "uToneA")
        uToneBLoc = GLES30.glGetUniformLocation(compositeProgram, "uToneB")

        oesTexture = IntArray(1).also { GLES30.glGenTextures(1, it, 0) }[0]
        GLES30.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTexture)
        GLES30.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        (ring.toList() + hold + still).forEach { it.allocate(uprightSize) }
        illumA.allocate(ILLUM_SIZE)
        illumB.allocate(ILLUM_SIZE)
        refSmall.allocate(SMALL)
        newSmall.allocate(SMALL)
        runCatching {
            OpenCv.ensureLoaded()
            refMat = Mat(SMALL_H, SMALL_W, CvType.CV_32F)
            newMat = Mat(SMALL_H, SMALL_W, CvType.CV_32F)
            window = Mat().also {
                Imgproc.createHanningWindow(it, org.opencv.core.Size(SMALL_W.toDouble(), SMALL_H.toDouble()), CvType.CV_32F)
            }
        }.onFailure { Log.w(TAG, "No lens-switch alignment", it) }
        inputTexture = SurfaceTexture(oesTexture).apply {
            setDefaultBufferSize(streamSize.width, streamSize.height)
            setOnFrameAvailableListener({ onFrame() }, handler)
        }
        inputSurface = Surface(inputTexture)
        previewEgl = egl.createWindowSurface(preview)
        previewSize = size
    }

    /** Toggles real-time GPU Local Smart HDR without restarting the camera session. */
    fun setHdrNrEnabled(enabled: Boolean) {
        hdrEnabled = enabled
        telemetry?.gpuHdrNr = enabled
        if (!enabled) {
            ettrEvPull = 0f
            smoothEvPull = 0f
            onHdrEvRequest?.invoke(0f)
        }
    }

    /** Toggles real-time balanced video denoise & detail enhancement. */
    fun setAiEnhanceEnabled(enabled: Boolean) {
        aiEnhanceEnabled = enabled
    }

    /** Updates live user HDR/Tone sliders (thread-safe, takes effect on next frame). */
    fun setToneTuning(tuning: ToneTuning) {
        toneTuning = tuning
    }

    /** From the capture results: which lens took the frame at [timestampNs], at what zoom. */
    fun onFrameInfo(timestampNs: Long, physicalId: String?, zoom: Float?) {
        frameInfo[timestampNs] = FrameInfo(physicalId, zoom)
    }

    /** The zoom the picture should show; used to animate the still frame during a lead. */
    override fun setDisplayZoom(zoom: Float) {
        displayZoom = zoom
    }

    /**
     * Zooming in onto another lens: hold the current centered frame and zoom it smoothly on the
     * display clock while the HAL switches physical lenses in the background.
     */
    fun beginLead() = handler.post {
        if (readySlot < 0) return@post
        ring[readySlot].copyTo(still, uprightSize)
        stillZoom = readyZoom ?: 1f
        stillCenterX = activeCenterX
        stillCenterY = activeCenterY
        stillCenterScale = activeCenterScale
        leading = true
        startTicking()
    }

    /** Animation arrived: crossfade once [expectedLens] delivers (or after [LEAD_WAIT_NS]). */
    fun endLead(expectedLens: String?) = handler.post {
        if (!leading) return@post
        leadArrivedNs = System.nanoTime()
        leadLens = expectedLens
        finishLeadIfReady()
    }

    private fun finishLeadIfReady() {
        if (!leading || leadArrivedNs == 0L) return
        val arrived = leadLens == null || readyLens == leadLens
        if (!arrived && System.nanoTime() - leadArrivedNs < LEAD_WAIT_NS) return
        if (!arrived) Log.d(TAG, "Lens $leadLens not there yet, crossfading anyway")
        still.copyTo(hold, uprightSize)
        holdZoom = stillZoom
        holdCenterX = stillCenterX
        holdCenterY = stillCenterY
        holdCenterScale = stillCenterScale
        leading = false
        leadArrivedNs = 0L
        blendFromLead = true
        startTicking()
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
        runCatching {
            onGl {
                if (::choreographer.isInitialized) choreographer.removeFrameCallback(tick)
                if (::inputTexture.isInitialized) inputTexture.setOnFrameAvailableListener(null)
                if (::egl.isInitialized) {
                    encoderEgl?.let(egl::releaseSurface)
                    previewEgl?.let(egl::releaseSurface)
                }
                encoderEgl = null
                previewEgl = null
                (ring.toList() + hold + still + illumA + illumB + refSmall + newSmall).forEach { it.release() }
                listOfNotNull(refMat, newMat, window).forEach { it.release() }
                if (oesTexture != 0) {
                    GLES30.glDeleteTextures(1, intArrayOf(oesTexture), 0)
                    oesTexture = 0
                }
                copyProgram?.release()
                copyProgram = null
                if (illumProgram != 0) {
                    GLES30.glDeleteProgram(illumProgram)
                    illumProgram = 0
                }
                if (compositeProgram != 0) {
                    GLES30.glDeleteProgram(compositeProgram)
                    compositeProgram = 0
                }
                if (::inputTexture.isInitialized) inputTexture.release()
                if (::egl.isInitialized) egl.release()
            }
        }.onFailure { Log.w(TAG, "Pipeline release failed", it) }
        if (::inputSurface.isInitialized) inputSurface.release()
        thread.quitSafely()
    }

    private fun animating() = leading || blending || blendFromLead

    private fun startTicking() {
        if (ticking) return
        ticking = true
        choreographer.postFrameCallback(tick)
    }

    private fun onFrame() {
        val preview = previewEgl ?: return
        val copy = copyProgram ?: return
        egl.makeCurrent(preview)
        inputTexture.updateTexImage()
        inputTexture.getTransformMatrix(stMatrix)

        val slot = (frameCount % RING).toInt()
        ringTimestamps[slot] = inputTexture.timestamp
        ring[slot].bind()
        GLES30.glViewport(0, 0, uprightSize.width, uprightSize.height)
        copy.draw(oesTexture, stMatrix)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        frameCount++
        lastCameraWallNs = System.nanoTime()

        if (frameCount < 2) return
        advance(((frameCount - 2) % RING).toInt())
        if (!animating()) render(fromCamera = true, preview = true)
    }

    /** A new frame is ready: detect lens switch and hold the outgoing centered frame. */
    private fun advance(slot: Int) {
        val timestamp = ringTimestamps[slot]
        val info = lookup(timestamp)
        val lens = info?.physicalId ?: readyLens
        val zoom = info?.zoom ?: readyZoom
        val switched = readySlot >= 0 && lens != null && readyLens != null && lens != readyLens
        val fadeUnderway = blending && timestamp - blendStartNs < BLEND_NS * 6 / 10
        if (switched && !leading && !fadeUnderway) {
            ring[readySlot].copyTo(hold, uprightSize)
            holdZoom = readyZoom ?: zoom ?: 1f
            holdCenterX = activeCenterX
            holdCenterY = activeCenterY
            holdCenterScale = activeCenterScale
            blendStartNs = maxOf(timestamp, lastOutNs)
            blending = true
            measureAlignment(slot, lens, holdZoom / (zoom ?: 1f), blendStartNs)
            startTicking()
            Log.d(TAG, "Lens $readyLens -> $lens at zoom $zoom: centered crossfade")
        } else if (lens != null && readyLens == null) {
            applyStoredCenter(lens)
        }
        readySlot = slot
        readyLens = lens
        readyZoom = zoom
        pruneFrameInfo(timestamp)
        finishLeadIfReady()
    }

    private fun applyStoredCenter(lens: String?) {
        if (lens == null || lens == mainPhysicalId) {
            activeCenterX = 0f
            activeCenterY = 0f
            activeCenterScale = 1f
            return
        }
        val saved = lensCenters[lens]
        if (saved != null) {
            activeCenterX = saved[0]
            activeCenterY = saved[1]
            activeCenterScale = safeCenterScale(activeCenterX, activeCenterY)
        } else {
            activeCenterX = 0f
            activeCenterY = 0f
            activeCenterScale = 1f
        }
    }

    private fun render(fromCamera: Boolean, preview: Boolean) {
        val previewSurface = previewEgl ?: return
        if (readySlot < 0) return
        val now = System.nanoTime()
        val frameTimestamp = ringTimestamps[readySlot]
        val outNs = when {
            lastOutNs == 0L -> frameTimestamp
            fromCamera -> maxOf(frameTimestamp, lastOutNs + 1_000_000L)
            else -> lastOutNs + (now - lastOutWallNs)
        }
        if (blendFromLead) {
            blendFromLead = false
            blendStartNs = outNs
            blending = true
            measureAlignment(readySlot, readyLens, holdZoom / (readyZoom ?: 1f), outNs)
        }
        val progress = if (blending) ((outNs - blendStartNs).toFloat() / BLEND_NS).coerceIn(0f, 1f) else 1f
        if (progress >= 1f) blending = false

        val frameZoom = readyZoom ?: 1f
        val slide = smootherstep((progress * SLIDE_SPEEDUP).coerceAtMost(1f))
        val gainLeft = 1f - smootherstep(((outNs - gainStartNs).toFloat() / GAIN_NS).coerceIn(0f, 1f))
        val layers = renderLayers.apply {
            if (leading) {
                stillOnly = true
                still = stillZoom / (displayZoom ?: stillZoom)
                stillCenterScale = this@LensBlendPipeline.stillCenterScale
                stillCenterX = this@LensBlendPipeline.stillCenterX
                stillCenterY = this@LensBlendPipeline.stillCenterY
                curScale = 1f
                curShiftX = 0f
                curShiftY = 0f
                hold = 1f
                holdCenterScale = 1f
                holdCenterX = 0f
                holdCenterY = 0f
                mix = 1f
                holdFeather = MIN_FEATHER
                holdShiftX = 0f
                holdShiftY = 0f
                gainR = 1f
                gainG = 1f
                gainB = 1f
            } else {
                // Scale-exact holdK so outgoing and incoming frames match 1:1 in object size during
                // the short 150ms crossfade (eliminating double-exposure ghosting on 5x <-> 1x).
                val holdK = (holdZoom / frameZoom) * (activeCenterScale / holdCenterScale.coerceAtLeast(0.75f))
                stillOnly = false
                still = 1f
                stillCenterScale = 1f
                stillCenterX = 0f
                stillCenterY = 0f
                curScale = activeCenterScale
                curShiftX = activeCenterX
                curShiftY = activeCenterY
                hold = holdK
                holdCenterScale = this@LensBlendPipeline.holdCenterScale
                holdCenterX = this@LensBlendPipeline.holdCenterX
                holdCenterY = this@LensBlendPipeline.holdCenterY
                mix = smootherstep(progress)
                holdFeather = holdFeather(holdK)
                holdShiftX = shiftX * slide
                holdShiftY = shiftY * slide
                gainR = 1f + (gain[0] - 1f) * gainLeft
                gainG = 1f + (gain[1] - 1f) * gainLeft
                gainB = 1f + (gain[2] - 1f) * gainLeft
            }
        }

        // Sample optional 360-degree Horizon Lock roll (identity when HLOCK is off).
        val gyro = gyroStabilizer
        if (gyro != null) {
            gyro.sampleScanline(frameTimestamp, telemetry?.exposureNs ?: 0L, 10_000_000L, frameZoom, 1f, eisSample)
        } else {
            eisSample[4] = 1f
            eisSample[5] = 0f
            eisSample[8] = 1f
        }

        // Update zero-stall Smart HDR tone params & 64x112 illumination map when Video HDR is active.
        val useHdr = hdrEnabled
        if (useHdr) {
            if (fromCamera && (toneFrameCounter++ % 4L == 0L)) {
                updateToneFromExposureMeta()
            }
            egl.makeCurrent(previewSurface)
            buildIlluminationMap(if (leading) still.texture else ring[readySlot].texture)
        }

        telemetry?.let {
            it.zoom = displayZoom ?: frameZoom
            it.activeLens = readyLens ?: "1x"
        }

        // Encode first on steady 30 fps grid so recording never stalls on preview VSync.
        val encoder = encoderEgl
        if (encoder != null && (lastEncodedNs == 0L || outNs >= lastEncodedNs + ENCODE_INTERVAL_NS - ENCODE_SLACK_NS)) {
            val encodeNs = if (lastEncodedNs == 0L || outNs - lastEncodedNs > 2 * ENCODE_INTERVAL_NS) outNs else lastEncodedNs + ENCODE_INTERVAL_NS
            egl.makeCurrent(encoder)
            telemetry?.logFrame()
            composite(readySlot, streamSize, sensorMat3, layers, applyHdr = useHdr)
            egl.swap(encoder, encodeNs)
            lastEncodedNs = encodeNs
        }

        if (preview) {
            egl.makeCurrent(previewSurface)
            composite(readySlot, previewSize, IDENTITY_MAT3, layers, applyHdr = useHdr)
            egl.swap(previewSurface, outNs)
        }

        lastOutNs = outNs
        lastOutWallNs = now
    }

    private fun updateToneFromExposureMeta() {
        val t = telemetry
        val iso = (t?.iso ?: 200).coerceAtLeast(50).toFloat()
        val expMs = ((t?.exposureNs ?: 10_000_000L) / 1_000_000f).coerceIn(0.05f, 33.3f)
        val exposureProduct = iso * expMs
        val brightFactor = (1f - (ln(exposureProduct / 40f) / ln(150f))).coerceIn(0f, 1f)
        val darkFactor = (ln(exposureProduct / 1500f) / ln(12f)).coerceIn(0f, 1f)

        val targetEv = -(brightFactor * 0.65f + (1f - darkFactor) * 0.10f).coerceIn(0f, 0.75f)
        ettrEvPull += (targetEv - ettrEvPull) * 0.10f
        onHdrEvRequest?.invoke(ettrEvPull)
        smoothEvPull += (-ettrEvPull - smoothEvPull) * 0.12f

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

    private fun buildIlluminationMap(srcTex: Int) {
        GLES30.glViewport(0, 0, ILLUM_W, ILLUM_H)
        GLES30.glUseProgram(illumProgram)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glUniform1i(illumUTexLoc, 0)
        val dx = 1f / ILLUM_W
        val dy = 1f / ILLUM_H
        illumA.bind()
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, srcTex)
        GLES30.glUniform2f(illumUDirLoc, dx * 1.5f, 0f)
        GLES30.glUniform1i(illumULumaPassLoc, 1)
        GlQuad.draw(illumAPosLoc)
        illumB.bind()
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, illumA.texture)
        GLES30.glUniform2f(illumUDirLoc, 0f, dy * 1.5f)
        GLES30.glUniform1i(illumULumaPassLoc, 0)
        GlQuad.draw(illumAPosLoc)
        illumA.bind()
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, illumB.texture)
        GLES30.glUniform2f(illumUDirLoc, dx * 3.0f, 0f)
        GlQuad.draw(illumAPosLoc)
        illumB.bind()
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, illumA.texture)
        GLES30.glUniform2f(illumUDirLoc, 0f, dy * 3.0f)
        GlQuad.draw(illumAPosLoc)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
    }

    private class Layers(
        var stillOnly: Boolean = false,
        var still: Float = 1f,
        var stillCenterScale: Float = 1f,
        var stillCenterX: Float = 0f,
        var stillCenterY: Float = 0f,
        var curScale: Float = 1f,
        var curShiftX: Float = 0f,
        var curShiftY: Float = 0f,
        var hold: Float = 1f,
        var holdCenterScale: Float = 1f,
        var holdCenterX: Float = 0f,
        var holdCenterY: Float = 0f,
        var mix: Float = 1f,
        var holdFeather: Float = MIN_FEATHER,
        var holdShiftX: Float = 0f,
        var holdShiftY: Float = 0f,
        var gainR: Float = 1f,
        var gainG: Float = 1f,
        var gainB: Float = 1f,
    )

    private fun smootherstep(x: Float): Float {
        val t = x.coerceIn(0f, 1f)
        return t * t * t * (t * (t * 6f - 15f) + 10f)
    }

    private fun holdFeather(holdK: Float) =
        (HOLD_FEATHER * ((holdK - 1f) * 6f).coerceIn(0f, 1f)).coerceAtLeast(MIN_FEATHER)

    private fun safeCenterScale(cx: Float, cy: Float): Float =
        (1f - 2f * maxOf(abs(cx), abs(cy))).coerceIn(0.80f, 1f)

    /**
     * Measures the exact optical parallax offset & RGB exposure ratio between the outgoing centered
     * frame (`hold`) and the raw incoming lens (`newSlot`).
     *
     * For auxiliary lenses (`0.6x` / `5x`), permanently absorbs up to ±[MAX_CENTER_SHIFT] into
     * `activeCenter` so all cameras stay locked on the same optical center as `1x` (`mainPhysicalId`),
     * while any tiny close-range residual glides smoothly over the 420 ms crossfade.
     */
    private fun measureAlignment(newSlot: Int, newLens: String?, holdK: Float, startNs: Long) {
        shiftX = 0f
        shiftY = 0f
        gain.fill(1f)
        val isMain = newLens == null || newLens == mainPhysicalId
        val ref = refMat
        val new = newMat
        if (ref == null || new == null) {
            applyStoredCenter(newLens)
            return
        }

        // Reference: outgoing frame matched 1:1 in scale to raw incoming frame (curScale = 1).
        val refScaleK = holdK / holdCenterScale.coerceAtLeast(0.75f)
        alignLayers.apply {
            stillOnly = false
            still = 1f
            curScale = 1f
            curShiftX = 0f
            curShiftY = 0f
            hold = refScaleK
            holdCenterScale = this@LensBlendPipeline.holdCenterScale
            holdCenterX = this@LensBlendPipeline.holdCenterX
            holdCenterY = this@LensBlendPipeline.holdCenterY
            mix = 0f
            holdFeather = holdFeather(refScaleK)
            holdShiftX = 0f
            holdShiftY = 0f
            gainR = 1f
            gainG = 1f
            gainB = 1f
        }
        drawSmall(refSmall, newSlot, alignLayers, ref)
        System.arraycopy(means, 0, refMeans, 0, 3)

        // Incoming: raw unshifted frame of the new lens.
        alignLayers.apply {
            hold = 1f
            holdCenterScale = 1f
            holdCenterX = 0f
            holdCenterY = 0f
            mix = 1f
            holdFeather = MIN_FEATHER
        }
        drawSmall(newSmall, newSlot, alignLayers, new)
        for (c in 0..2) {
            gain[c] = if (means[c] > 4f) (refMeans[c] / means[c]).coerceIn(MIN_GAIN, MAX_GAIN) else 1f
        }
        gainStartNs = startNs

        val shift = Imgproc.phaseCorrelate(ref, new, window, phaseResponse)
        val dx = (shift.x / SMALL_W).toFloat()
        val dy = (shift.y / SMALL_H).toFloat()
        val reliable = phaseResponse[0] >= MIN_ALIGN_RESPONSE && abs(dx) <= MAX_ALIGN && abs(dy) <= MAX_ALIGN

        if (!reliable) {
            applyStoredCenter(newLens)
            Log.d(TAG, "Lens $newLens: weak align (${phaseResponse[0]}), reused center=($activeCenterX,$activeCenterY)")
            return
        }

        if (isMain) {
            // Main 1x stays anchored at (0, 0) with full uncropped FOV; glide any residual smoothly.
            activeCenterX = 0f
            activeCenterY = 0f
            activeCenterScale = 1f
            shiftX = dx
            shiftY = dy
        } else {
            // Center the auxiliary lens onto the outgoing 1x optical axis immediately when confident.
            val targetCx = dx.coerceIn(-MAX_CENTER_SHIFT, MAX_CENTER_SHIFT)
            val targetCy = dy.coerceIn(-MAX_CENTER_SHIFT, MAX_CENTER_SHIFT)
            val prev = lensCenters[newLens]
            val finalCx = if (prev != null && phaseResponse[0] < 0.25) prev[0] * 0.40f + targetCx * 0.60f else targetCx
            val finalCy = if (prev != null && phaseResponse[0] < 0.25) prev[1] * 0.40f + targetCy * 0.60f else targetCy
            lensCenters[newLens] = floatArrayOf(finalCx, finalCy)
            activeCenterX = finalCx
            activeCenterY = finalCy
            activeCenterScale = safeCenterScale(finalCx, finalCy)
            // Residual parallax beyond the centered crop glides cleanly over the short crossfade.
            shiftX = dx - finalCx
            shiftY = dy - finalCy
        }
        Log.d(
            TAG,
            "Lens $newLens aligned: raw=($dx,$dy) center=($activeCenterX,$activeCenterY) scale=$activeCenterScale rem=($shiftX,$shiftY) resp=${phaseResponse[0]}",
        )
    }

    private fun drawSmall(target: GlTarget, slot: Int, layers: Layers, into: Mat) {
        target.bind()
        composite(slot, SMALL, IDENTITY_MAT3, layers, applyHdr = false)
        readback.clear()
        GLES30.glReadPixels(0, 0, SMALL_W, SMALL_H, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, readback)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        readback.get(readbackBytes)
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
                val r = readbackBytes[bIdx].toInt() and 0xff
                val g = readbackBytes[bIdx + 1].toInt() and 0xff
                val b = readbackBytes[bIdx + 2].toInt() and 0xff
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
        means[0] = sumR / count
        means[1] = sumG / count
        means[2] = sumB / count
        into.put(0, 0, luma)
    }

    private fun composite(slot: Int, size: Size, outMatrix: FloatArray, layers: Layers, applyHdr: Boolean) {
        GLES30.glViewport(0, 0, size.width, size.height)
        GLES30.glUseProgram(compositeProgram)
        bindTexture(0, ring[slot].texture, uCurLoc)
        bindTexture(1, hold.texture, uHoldLoc)
        bindTexture(2, still.texture, uStillLoc)
        bindTexture(3, illumB.texture, uIllumLoc)
        GLES30.glUniform1f(uMixLoc, layers.mix)
        GLES30.glUniform1f(uCurScaleLoc, layers.curScale)
        GLES30.glUniform2f(uCurShiftLoc, layers.curShiftX, layers.curShiftY)
        GLES30.glUniform1f(uHoldKLoc, layers.hold)
        GLES30.glUniform1f(uHoldCenterScaleLoc, layers.holdCenterScale)
        GLES30.glUniform2f(uHoldCenterLoc, layers.holdCenterX, layers.holdCenterY)
        GLES30.glUniform1f(uStillKLoc, layers.still)
        GLES30.glUniform1f(uStillCenterScaleLoc, layers.stillCenterScale)
        GLES30.glUniform2f(uStillCenterLoc, layers.stillCenterX, layers.stillCenterY)
        GLES30.glUniform1i(uStillOnlyLoc, if (layers.stillOnly) 1 else 0)
        GLES30.glUniform1f(uHoldFeatherLoc, layers.holdFeather)
        GLES30.glUniform2f(uHoldShiftLoc, layers.holdShiftX, layers.holdShiftY)
        GLES30.glUniform3f(uGainLoc, layers.gainR, layers.gainG, layers.gainB)
        GLES30.glUniformMatrix3fv(uOutLoc, 1, false, outMatrix, 0)
        GLES30.glUniform1i(uHdrOnLoc, if (applyHdr) 1 else 0)
        GLES30.glUniform1f(uEvPullLoc, smoothEvPull)
        GLES30.glUniform1f(uShadowLiftLoc, smoothShadowLift)
        GLES30.glUniform1f(uHiCompressLoc, smoothHiCompress)
        GLES30.glUniform2f(uRollRotLoc, eisSample[4], eisSample[5])
        GLES30.glUniform1f(uRollScaleLoc, if (size != SMALL) eisSample[8] else 1f)
        GLES30.glUniform1f(uRollAspectLoc, uprightAspect)
        if (uAiOnLoc >= 0) {
            GLES30.glUniform1i(uAiOnLoc, if (aiEnhanceEnabled && size != SMALL) 1 else 0)
            val iso = (telemetry?.iso ?: 150).toFloat()
            val isoNorm = ((iso - 80f) / 1600f).coerceIn(0f, 1f)
            GLES30.glUniform1f(uNoiseFloorLoc, 0.008f + isoNorm * 0.036f)
            GLES30.glUniform2f(
                uTexelLoc,
                1f / uprightSize.width.coerceAtLeast(1),
                1f / uprightSize.height.coerceAtLeast(1),
            )
        }
        val tt = toneTuning
        if (uToneALoc >= 0) {
            GLES30.glUniform4f(uToneALoc, tt.hiAdj, tt.shdAdj, tt.conAdj, tt.satAdj)
            GLES30.glUniform4f(uToneBLoc, tt.nrScale, tt.detScale, 0f, 0f)
        }
        GlQuad.draw(aPosLoc)
    }

    private fun bindTexture(unit: Int, texture: Int, uniformLoc: Int) {
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0 + unit)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texture)
        GLES30.glUniform1i(uniformLoc, unit)
    }

    /** Result for a buffer timestamp, allowing dynamic monotonic <-> boottime offset & jitter. */
    private fun lookup(timestamp: Long): FrameInfo? {
        val offset = SystemClock.elapsedRealtimeNanos() - System.nanoTime()
        frameInfo[timestamp]?.let { return it }
        frameInfo[timestamp + offset]?.let { return it }
        return frameInfo.entries.firstOrNull { (key, _) ->
            abs(key - timestamp) < MATCH_TOLERANCE_NS || abs(key - (timestamp + offset)) < MATCH_TOLERANCE_NS
        }?.value
    }

    private fun pruneFrameInfo(shown: Long) {
        if (frameInfo.size < MAX_FRAME_INFO) return
        val offset = SystemClock.elapsedRealtimeNanos() - System.nanoTime()
        val cutoff = minOf(shown, shown + offset) - 1_000_000_000L
        frameInfo.keys.removeAll { it < cutoff }
    }

    private fun <T> onGl(block: () -> T): T {
        if (Thread.currentThread() === thread) return block()
        val task = FutureTask(block)
        handler.post(task)
        return task.get()
    }

    private companion object {
        const val TAG = "zeMaster"
        const val RING = 3
        // Crisp 150 ms crossfade (~4-5 frames at 30fps): erases the hard cut without ever causing
        // double-exposure ghosting on moving subjects or active zoom-out.
        const val BLEND_NS = 150_000_000L
        const val SLIDE_SPEEDUP = 1.15f
        const val ENCODE_INTERVAL_NS = 33_333_333L
        const val ENCODE_SLACK_NS = 6_000_000L
        const val STALL_NS = 45_000_000L
        const val LEAD_WAIT_NS = 750_000_000L
        const val GAIN_NS = 500_000_000L
        const val MIN_GAIN = 0.62f
        const val MAX_GAIN = 1.58f
        // Up to ±9.5% permanent optical centering per auxiliary lens (covers 5x tele parallax fully).
        const val MAX_CENTER_SHIFT = 0.095f
        const val SMALL_W = 180
        const val SMALL_H = 320
        val SMALL = Size(SMALL_W, SMALL_H)
        const val ILLUM_W = 64
        const val ILLUM_H = 112
        val ILLUM_SIZE = Size(ILLUM_W, ILLUM_H)
        const val MIN_ALIGN_RESPONSE = 0.08
        const val MAX_ALIGN = 0.22f
        const val MATCH_TOLERANCE_NS = 6_000_000L
        const val MAX_FRAME_INFO = 64
        const val HOLD_FEATHER = 0.14f
        const val MIN_FEATHER = 1e-4f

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

        const val COMPOSITE_FRAGMENT = """#version 300 es
precision highp float;
in vec2 vTc;
uniform sampler2D uCur;
uniform sampler2D uHold;
uniform sampler2D uStill;
uniform sampler2D uIllum;
uniform float uMix;
uniform float uCurScale;
uniform vec2 uCurShift;
uniform float uHoldK;
uniform float uHoldCenterScale;
uniform vec2 uHoldCenter;
uniform float uStillK;
uniform float uStillCenterScale;
uniform vec2 uStillCenter;
uniform bool uStillOnly;
uniform float uHoldFeather;
uniform vec2 uHoldShift;
uniform vec3 uGain;
uniform mat3 uOut;
uniform int uHdrOn;
uniform float uEvPull;
uniform float uShadowLift;
uniform float uHiCompress;
uniform vec2 uRollRot;
uniform float uRollScale;
uniform float uRollAspect;
uniform int uAiOn;
uniform float uNoiseFloor;
uniform vec2 uTexel;
uniform vec4 uToneA;
uniform vec4 uToneB;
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
        float detailAmt = 0.06 * (1.0 - isoNorm * 0.35) * (1.0 - skinW * 0.65) * uToneB.y;
        float edgeMask = smoothstep(nf * 1.25, nf * 4.0, localRange);
        float lumaMask = smoothstep(0.07, 0.26, cleanY) * (1.0 - smoothstep(0.86, 0.99, cleanY));
        float haloDamp = 1.0 / (1.0 + localRange * 4.8);
        float maxB = 0.028 * mix(0.5, 1.5, clamp(uToneB.y * 0.5, 0.0, 1.0));
        deltaY = clamp((cleanY - yAvg) * detailAmt * edgeMask * lumaMask * haloDamp * 2.0, -maxB, maxB);
    }
    float outY = clamp(cleanY + deltaY, 0.0, 1.0);
    float yScale = clamp(outY / max(cleanY, 0.015), 0.88, 1.12);
    return clamp(vec3(outY) + cleanChroma * mix(1.0, yScale, 0.70), 0.0, 1.0);
}

vec3 safeToLin(vec3 c) {
    return step(vec3(0.0002), c) * pow(clamp(c, 0.0002, 1.0), vec3(2.2));
}

vec3 safeToSrgb(vec3 lin) {
    return step(vec3(0.0001), lin) * pow(clamp(lin, 0.0001, 1.0), vec3(0.45454545));
}

vec3 gamutPreserveHue(vec3 linRgb, float targetY) {
    float mx = max(linRgb.r, max(linRgb.g, linRgb.b));
    if (mx <= 1.0) return max(linRgb, vec3(0.0));
    float y = clamp(targetY, 0.0, 0.999);
    float t = (1.0 - y) / max(mx - y, 0.0001);
    return clamp(mix(vec3(y), linRgb, t), 0.0, 1.0);
}

float softContrastCurve(float ySrgb, float relax, float shadowOpen) {
    float y = clamp(ySrgb, 0.0, 1.0);
    float invS = sin(6.2831853 * y) * 0.15915494;
    float oneMinus = 1.0 - y;
    float toe = shadowOpen * y * oneMinus * oneMinus * oneMinus * 3.0;
    return clamp(y + relax * invS + toe, 0.0, 1.0);
}

vec3 applyAppleTone(vec3 c, float envLuma, bool hdrOn) {
    const vec3 LW = vec3(0.2126, 0.7152, 0.0722);
    vec3 lin = safeToLin(c);
    float yLin = max(dot(lin, LW), 0.0001);
    float ySrgb = pow(yLin, 0.45454545);
    float yOutLin;
    if (hdrOn) {
        float edgeGap = abs(ySrgb - envLuma);
        float edgeSnap = smoothstep(0.10, 0.28, edgeGap);
        float guide = mix(mix(envLuma, ySrgb, 0.25), ySrgb, edgeSnap);
        float effShdPull = min(uEvPull * 0.92, 1.32);
        float effMidPull = min(uEvPull * 0.76, 1.00);
        float shdStops = effShdPull + uShadowLift + 0.04 + uToneA.y * 0.55;
        float midStops = effMidPull + uShadowLift * 0.06 + uToneA.y * 0.14;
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
        float yMidSrgb = (yHdr > 0.0001) ? pow(clamp(yHdr, 0.0001, 1.0), 0.45454545) : 0.0;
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
    float skinW = skinToneWeight(tmpSrgb);
    float neonTame = 1.0 / (1.0 + max(0.0, sat - 0.74) * 0.40);
    float skinOrangeGuard = 1.0 / (1.0 + max(0.0, sat - 0.52) * 0.35 * skinW);
    float skyVivid = hdrOn ? (smoothstep(0.32, 0.78, ySrgb) * clamp(uEvPull * 0.04, 0.0, 0.06) * (1.0 - skinW)) : 0.0;
    float baseCalm = (hdrOn ? mix(0.98 + skyVivid, 0.99, skinW) : mix(0.96, 0.99, skinW)) * (1.0 + uToneA.w * 0.30);
    float satGain = clamp(baseCalm * neonTame * skinOrangeGuard, 0.40, 1.32);
    vec3 finalLin = max(vec3(0.0), mix(vec3(yOutLin), inGamut, satGain));
    vec3 outSrgb = safeToSrgb(finalLin);
    float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    return clamp(outSrgb + (ign - 0.5) / 255.0, 0.0, 1.0);
}

void main() {
    vec2 uv = (uOut * vec3(vTc, 1.0)).xy;
    if (uRollScale < 0.999) {
        vec2 p = (uv - 0.5) * uRollScale;
        p.x *= uRollAspect;
        p = vec2(p.x * uRollRot.x + p.y * uRollRot.y, -p.x * uRollRot.y + p.y * uRollRot.x);
        p.x /= uRollAspect;
        uv = clamp(0.5 + p, 0.0, 1.0);
    }
    vec2 curUv = clamp(0.5 + (uv - 0.5) * uCurScale + uCurShift, 0.0, 1.0);
    vec2 illumUv = curUv;
    vec3 rgb;
    if (uStillOnly) {
        vec2 stillUv = clamp(0.5 + (uv - 0.5) * uStillK * uStillCenterScale + uStillCenter, 0.0, 1.0);
        illumUv = stillUv;
        rgb = texture(uStill, stillUv).rgb;
    } else {
        rgb = min(texture(uCur, curUv).rgb * uGain, vec3(1.0));
        if ((uAiOn != 0 || uHdrOn != 0) && uMix >= 0.999) {
            vec3 n = min(texture(uCur, clamp(curUv + vec2(0.0, uTexel.y), 0.0, 1.0)).rgb * uGain, vec3(1.0));
            vec3 s = min(texture(uCur, clamp(curUv - vec2(0.0, uTexel.y), 0.0, 1.0)).rgb * uGain, vec3(1.0));
            vec3 e = min(texture(uCur, clamp(curUv + vec2(uTexel.x, 0.0), 0.0, 1.0)).rgb * uGain, vec3(1.0));
            vec3 w = min(texture(uCur, clamp(curUv - vec2(uTexel.x, 0.0), 0.0, 1.0)).rgb * uGain, vec3(1.0));
            rgb = balancedVideoEnhance(rgb, n, s, e, w, uAiOn != 0);
        }
        if (uMix < 1.0) {
            vec2 holdUv = 0.5 + (uv - uHoldShift - 0.5) * uHoldK * uHoldCenterScale + uHoldCenter;
            vec2 d = min(holdUv, 1.0 - holdUv);
            float edge = smoothstep(0.0, uHoldFeather, min(d.x, d.y));
            vec3 holdRgb = texture(uHold, clamp(holdUv, 0.0, 1.0)).rgb;
            rgb = mix(rgb, holdRgb, (1.0 - uMix) * edge);
        }
    }
    if (uHdrOn != 0) {
        float env = texture(uIllum, illumUv).r;
        rgb = applyAppleTone(rgb, env, true);
    } else if (uAiOn != 0) {
        rgb = applyAppleTone(rgb, 0.5, false);
    }
    color = vec4(rgb, 1.0);
}"""
    }
}
