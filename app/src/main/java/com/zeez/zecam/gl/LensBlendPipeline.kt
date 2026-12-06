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
import com.zeez.zecam.hdr.OpenCv
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.imgproc.Imgproc
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.FutureTask
import kotlin.math.abs

/**
 * Video frames go camera -> GPU -> preview and encoder, so that lens switches inside the logical
 * camera look like one continuous zoom instead of a cut.
 *
 * Measured on this phone: the HAL can't keep the other lenses streaming (too few RAW pipes), it
 * starts a switch only once the zoom reaches that lens, and while the new sensor starts it sends
 * no frames at all for 100-365 ms, whatever the EIS mode. Then the new lens arrives with another
 * exposure, colour and a little parallax. So, like the stock cameras do it:
 *  - after a switch the last frame of the old lens is held and faded into the new one ([BLEND_NS]);
 *  - for a zoom-in onto another lens the camera is sent ahead and the picture shows the last
 *    frame zoomed digitally until the animation arrives ([beginLead]/[endLead]);
 *  - while either runs, the picture is drawn on the display's clock, not the camera's, so a
 *    stalled camera doesn't stall the animation; the encoder gets a frame every ~33 ms;
 *  - the held frame doesn't just fade: it slides to where the new lens has the scene (measured
 *    by phase correlation of small copies of both; 5-15% of the picture at 5x, lens parallax),
 *    so the switch reads as a short glide instead of a sideways jump. The new lens stays in its
 *    own framing (shifting it would need a zoom to hide its edge);
 *  - the new lens starts with the old one's exposure and colour (mean RGB ratio of the same
 *    copies) and eases to its own over [GAIN_NS].
 *
 * Camera frames are shown one frame late: the capture result that says which lens took a frame
 * can arrive after the frame itself, and the first frame of a new lens must already be blended.
 *
 * [streamSize] is the camera buffer size (sensor orientation); [sensorOrientation] how far that
 * is rotated from upright. Everything is kept upright internally; the encoder gets the sensor
 * orientation back, so the recorder's orientation hint stays as it was.
 */
class LensBlendPipeline(
    private val streamSize: Size,
    private val sensorOrientation: Int,
) : FramePipeline {
    private val thread = HandlerThread("LensBlendGL", Process.THREAD_PRIORITY_URGENT_DISPLAY).apply { start() }
    private val handler = Handler(thread.looper)

    private class FrameInfo(val physicalId: String?, val zoom: Float?)
    // Sensor timestamp -> lens and zoom, from the capture results (camera thread).
    private val frameInfo = ConcurrentHashMap<Long, FrameInfo>()
    // Buffer timestamps are monotonic while results may be boot time; the gap between the clocks.
    private val clockOffsetNs = SystemClock.elapsedRealtimeNanos() - System.nanoTime()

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

    // Upright frame buffers: the last camera frames, the frame held for a crossfade, and the
    // still frame shown during a lead.
    private val uprightSize = if (sensorOrientation % 180 == 0) streamSize else Size(streamSize.height, streamSize.width)
    private val ring = Array(RING) { GlTarget() }
    private val ringTimestamps = LongArray(RING)
    private val hold = GlTarget()
    private val still = GlTarget()
    private var frameCount = 0L

    // The newest frame whose capture result is in: what the picture shows.
    private var readySlot = -1
    private var readyLens: String? = null
    private var readyZoom: Float? = null

    private var blending = false
    private var blendStartNs = 0L
    private var holdZoom = 1f
    private var stillZoom = 1f
    private var leading = false
    // endLead was called: start the crossfade from the still frame on the next picture.
    private var blendFromLead = false
    // When the lead's animation arrived, and which lens it waits for.
    private var leadArrivedNs = 0L
    private var leadLens: String? = null

    // At a lens switch: where the new lens has the scene relative to the held frame (picture
    // units), and the RGB gains that give it the held frame's exposure and colour.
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

    // Output clock: timestamps of what was last drawn, for the picture and for the encoder.
    private var lastOutNs = 0L
    private var lastOutWallNs = 0L
    private var lastEncodedNs = 0L
    private var lastCameraWallNs = 0L
    private var ticking = false

    // Zoom the picture should show, from the UI; null = whatever the camera delivers.
    @Volatile
    private var displayZoom: Float? = null

    private var copyProgram: OesCopyProgram? = null
    private var compositeProgram = 0
    private var aPosLoc = -1
    private var uCurLoc = -1
    private var uHoldLoc = -1
    private var uStillLoc = -1
    private var uMixLoc = -1
    private var uHoldKLoc = -1
    private var uStillKLoc = -1
    private var uStillOnlyLoc = -1
    private var uHoldFeatherLoc = -1
    private var uHoldShiftLoc = -1
    private var uGainLoc = -1
    private var uOutLoc = -1
    private val sensorMat3 = toSensorMat3(sensorOrientation)
    private val renderLayers = Layers()
    private val alignLayers = Layers()
    private val stMatrix = FloatArray(16)

    private val tick: Choreographer.FrameCallback = Choreographer.FrameCallback {
        finishLeadIfReady()
        val stalled = System.nanoTime() - lastCameraWallNs > STALL_NS
        when {
            animating() -> render(fromCamera = false, preview = true)
            // The camera stopped sending (lens start-up): keep the video's frame rate steady.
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
        compositeProgram = glProgram(QUAD_VERTEX, COMPOSITE_FRAGMENT)
        aPosLoc = GLES30.glGetAttribLocation(compositeProgram, "aPos")
        uCurLoc = GLES30.glGetUniformLocation(compositeProgram, "uCur")
        uHoldLoc = GLES30.glGetUniformLocation(compositeProgram, "uHold")
        uStillLoc = GLES30.glGetUniformLocation(compositeProgram, "uStill")
        uMixLoc = GLES30.glGetUniformLocation(compositeProgram, "uMix")
        uHoldKLoc = GLES30.glGetUniformLocation(compositeProgram, "uHoldK")
        uStillKLoc = GLES30.glGetUniformLocation(compositeProgram, "uStillK")
        uStillOnlyLoc = GLES30.glGetUniformLocation(compositeProgram, "uStillOnly")
        uHoldFeatherLoc = GLES30.glGetUniformLocation(compositeProgram, "uHoldFeather")
        uHoldShiftLoc = GLES30.glGetUniformLocation(compositeProgram, "uHoldShift")
        uGainLoc = GLES30.glGetUniformLocation(compositeProgram, "uGain")
        uOutLoc = GLES30.glGetUniformLocation(compositeProgram, "uOut")
        oesTexture = IntArray(1).also { GLES30.glGenTextures(1, it, 0) }[0]
        GLES30.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTexture)
        GLES30.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        (ring.toList() + hold + still).forEach { it.allocate(uprightSize) }
        refSmall.allocate(SMALL)
        newSmall.allocate(SMALL)
        // Alignment is optional: without OpenCV switches are crossfaded only.
        runCatching {
            OpenCv.ensureLoaded()
            refMat = Mat(SMALL_H, SMALL_W, CvType.CV_32F)
            newMat = Mat(SMALL_H, SMALL_W, CvType.CV_32F)
            window = Mat().also { Imgproc.createHanningWindow(it, org.opencv.core.Size(SMALL_W.toDouble(), SMALL_H.toDouble()), CvType.CV_32F) }
        }.onFailure { Log.w(TAG, "No lens-switch alignment", it) }
        inputTexture = SurfaceTexture(oesTexture).apply {
            setDefaultBufferSize(streamSize.width, streamSize.height)
            setOnFrameAvailableListener({ onFrame() }, handler)
        }
        inputSurface = Surface(inputTexture)
        previewEgl = egl.createWindowSurface(preview)
        previewSize = size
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
     * The camera is about to jump ahead to a further zoom (to start its lens switch early) while
     * the picture keeps animating from here. Until [endLead] the picture is the current frame,
     * held still and zoomed digitally along with [setDisplayZoom]. (Compositing it with the
     * camera's frames left visible seams: the zoom the HAL reports per frame runs ahead of the
     * picture, and EIS and parallax never let the two line up.)
     */
    fun beginLead() = handler.post {
        if (readySlot < 0) return@post
        ring[readySlot].copyTo(still, uprightSize)
        stillZoom = readyZoom ?: 1f
        leading = true
        startTicking()
    }

    /**
     * The animation has arrived. Once [expectedLens] (the lens at the target zoom) delivers, or
     * after [LEAD_WAIT_NS], crossfade from the still frame to the camera: otherwise the picture
     * would first show the old lens cropped to the target zoom, soft, until the HAL switches.
     */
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
                (ring.toList() + hold + still + refSmall + newSmall).forEach { it.release() }
                listOfNotNull(refMat, newMat, window).forEach { it.release() }
                if (oesTexture != 0) {
                    GLES30.glDeleteTextures(1, intArrayOf(oesTexture), 0)
                    oesTexture = 0
                }
                copyProgram?.release()
                copyProgram = null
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

        // Copy the new frame upright into the ring.
        val slot = (frameCount % RING).toInt()
        ringTimestamps[slot] = inputTexture.timestamp
        ring[slot].bind()
        GLES30.glViewport(0, 0, uprightSize.width, uprightSize.height)
        copy.draw(oesTexture, stMatrix)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        frameCount++
        lastCameraWallNs = System.nanoTime()

        // The previous frame's capture result has arrived by now: it becomes the picture.
        if (frameCount < 2) return
        advance(((frameCount - 2) % RING).toInt())
        // While animating the display clock draws; otherwise every camera frame does.
        if (!animating()) render(fromCamera = true, preview = true)
    }

    /** A new frame is ready: notice a lens switch and hold the last frame of the old lens. */
    private fun advance(slot: Int) {
        val timestamp = ringTimestamps[slot]
        val info = lookup(timestamp)
        val lens = info?.physicalId ?: readyLens
        val zoom = info?.zoom ?: readyZoom
        val switched = readySlot >= 0 && lens != null && readyLens != null && lens != readyLens
        // The HAL sometimes flips back and forth around a switch point; one fade covers that.
        val fadeUnderway = blending && timestamp - blendStartNs < BLEND_NS * 6 / 10
        if (switched && !leading && !fadeUnderway) {
            ring[readySlot].copyTo(hold, uprightSize)
            holdZoom = readyZoom ?: zoom ?: 1f
            blendStartNs = maxOf(timestamp, lastOutNs)
            blending = true
            measureAlignment(slot, holdZoom / (zoom ?: 1f), blendStartNs)
            startTicking()
            Log.d(TAG, "Lens $readyLens -> $lens at zoom $zoom: crossfading")
        }
        readySlot = slot
        readyLens = lens
        readyZoom = zoom
        pruneFrameInfo(timestamp)
        finishLeadIfReady()
    }

    /**
     * Draws the picture: from a new camera frame, or from the display clock while animating
     * (then possibly the same camera frame again, or none at all while the HAL is switching).
     */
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
            measureAlignment(readySlot, holdZoom / (readyZoom ?: 1f), outNs)
        }
        val progress = if (blending) ((outNs - blendStartNs).toFloat() / BLEND_NS).coerceIn(0f, 1f) else 1f
        if (progress >= 1f) blending = false

        val frameZoom = readyZoom ?: 1f
        // The held frame glides to the new lens's framing a little ahead of fading out.
        val slide = smoothstep((progress * SLIDE_SPEEDUP).coerceAtMost(1f))
        // How much of the exposure/colour correction is left.
        val gainLeft = 1f - smoothstep(((outNs - gainStartNs).toFloat() / GAIN_NS).coerceIn(0f, 1f))
        val layers = renderLayers.apply {
            if (leading) {
                stillOnly = true
                still = stillZoom / (displayZoom ?: stillZoom)
                hold = 1f
                mix = 1f
                holdFeather = MIN_FEATHER
                holdShiftX = 0f
                holdShiftY = 0f
                gainR = 1f
                gainG = 1f
                gainB = 1f
            } else {
                // Held frame at its zoom relative to the current one; where it is narrower its edge
                // is soft instead of a visible border.
                val holdK = holdZoom / frameZoom
                stillOnly = false
                still = 1f
                hold = holdK
                mix = smoothstep(progress)
                holdFeather = holdFeather(holdK)
                holdShiftX = shiftX * slide
                holdShiftY = shiftY * slide
                gainR = 1f + (gain[0] - 1f) * gainLeft
                gainG = 1f + (gain[1] - 1f) * gainLeft
                gainB = 1f + (gain[2] - 1f) * gainLeft
            }
        }

        if (preview) {
            egl.makeCurrent(previewSurface)
            composite(readySlot, previewSize, IDENTITY_MAT3, layers)
            egl.swap(previewSurface, outNs)
        }

        // The encoder gets frames on a steady 30 fps grid, whatever drew them (camera frame,
        // display clock or a camera stall); a gap or burst in its timestamps reads as a stutter.
        val encoder = encoderEgl
        if (encoder != null && (lastEncodedNs == 0L || outNs >= lastEncodedNs + ENCODE_INTERVAL_NS - ENCODE_SLACK_NS)) {
            val encodeNs = if (lastEncodedNs == 0L || outNs - lastEncodedNs > 2 * ENCODE_INTERVAL_NS) outNs else lastEncodedNs + ENCODE_INTERVAL_NS
            egl.makeCurrent(encoder)
            composite(readySlot, streamSize, sensorMat3, layers)
            egl.swap(encoder, encodeNs)
            lastEncodedNs = encodeNs
        }
        lastOutNs = outNs
        lastOutWallNs = now
    }

    /**
     * What to draw: the camera frame, or (lead) only the still frame at scale [still]; over it
     * the held frame at scale [hold] (layer zoom / picture zoom), faded by [mix] (1 = gone).
     */
    private class Layers(
        var stillOnly: Boolean = false,
        var still: Float = 1f,
        var hold: Float = 1f,
        var mix: Float = 1f,
        var holdFeather: Float = MIN_FEATHER,
        // The held frame's content is drawn moved by this much (picture units).
        var holdShiftX: Float = 0f,
        var holdShiftY: Float = 0f,
        // Multiplies the camera frame's colour.
        var gainR: Float = 1f,
        var gainG: Float = 1f,
        var gainB: Float = 1f,
    )

    private fun smoothstep(x: Float) = x * x * (3 - 2 * x)

    private fun holdFeather(holdK: Float) = (HOLD_FEATHER * ((holdK - 1f) * 8f).coerceIn(0f, 1f)).coerceAtLeast(MIN_FEATHER)

    /**
     * Where does the new lens ([newSlot]) have the scene, relative to the picture just shown
     * (the held frame at [holdK])? Draws both small, reads them back and phase-correlates them.
     */
    private fun measureAlignment(newSlot: Int, holdK: Float, startNs: Long) {
        shiftX = 0f
        shiftY = 0f
        gain.fill(1f)
        val ref = refMat ?: return
        val new = newMat ?: return
        alignLayers.apply {
            stillOnly = false
            still = 1f
            hold = holdK
            mix = 0f
            holdFeather = holdFeather(holdK)
            holdShiftX = 0f
            holdShiftY = 0f
            gainR = 1f
            gainG = 1f
            gainB = 1f
        }
        drawSmall(refSmall, newSlot, alignLayers, ref)
        System.arraycopy(means, 0, refMeans, 0, 3)
        alignLayers.apply {
            hold = 1f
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
        if (phaseResponse[0] < MIN_ALIGN_RESPONSE || abs(dx) > MAX_ALIGN || abs(dy) > MAX_ALIGN) {
            Log.d(TAG, "Lens switch: no reliable shift ($dx, $dy), response ${phaseResponse[0]}; gains ${gain.joinToString()}")
            return
        }
        shiftX = dx
        shiftY = dy
        Log.d(TAG, "Lens switch: scene moved ($dx, $dy) of the picture (response ${phaseResponse[0]}), gains ${gain.joinToString()}")
    }

    private fun drawSmall(target: GlTarget, slot: Int, layers: Layers, into: Mat) {
        target.bind()
        composite(slot, SMALL, IDENTITY_MAT3, layers)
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
                // Exposure/colour from the middle, which both lenses see whatever the shift.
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

    private fun composite(slot: Int, size: Size, outMatrix: FloatArray, layers: Layers) {
        GLES30.glViewport(0, 0, size.width, size.height)
        GLES30.glUseProgram(compositeProgram)
        bindTexture(0, ring[slot].texture, uCurLoc)
        bindTexture(1, hold.texture, uHoldLoc)
        bindTexture(2, still.texture, uStillLoc)
        GLES30.glUniform1f(uMixLoc, layers.mix)
        GLES30.glUniform1f(uHoldKLoc, layers.hold)
        GLES30.glUniform1f(uStillKLoc, layers.still)
        GLES30.glUniform1i(uStillOnlyLoc, if (layers.stillOnly) 1 else 0)
        GLES30.glUniform1f(uHoldFeatherLoc, layers.holdFeather)
        GLES30.glUniform2f(uHoldShiftLoc, layers.holdShiftX, layers.holdShiftY)
        GLES30.glUniform3f(uGainLoc, layers.gainR, layers.gainG, layers.gainB)
        GLES30.glUniformMatrix3fv(uOutLoc, 1, false, outMatrix, 0)
        GlQuad.draw(aPosLoc)
    }

    private fun bindTexture(unit: Int, texture: Int, uniformLoc: Int) {
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0 + unit)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texture)
        GLES30.glUniform1i(uniformLoc, unit)
    }

    /** Result for a buffer timestamp, allowing for the two clocks and sub-ms differences. */
    private fun lookup(timestamp: Long): FrameInfo? {
        frameInfo[timestamp]?.let { return it }
        frameInfo[timestamp + clockOffsetNs]?.let { return it }
        return frameInfo.entries.firstOrNull { (key, _) ->
            abs(key - timestamp) < MATCH_TOLERANCE_NS || abs(key - timestamp - clockOffsetNs) < MATCH_TOLERANCE_NS
        }?.value
    }

    private fun pruneFrameInfo(shown: Long) {
        if (frameInfo.size < MAX_FRAME_INFO) return
        val cutoff = minOf(shown, shown + clockOffsetNs) - 1_000_000_000L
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
        const val BLEND_NS = 350_000_000L
        // The held frame reaches the new framing at 1 / this of the crossfade.
        const val SLIDE_SPEEDUP = 1.25f
        const val ENCODE_INTERVAL_NS = 33_333_333L
        // A frame this much early still counts as on time (the display clock ticks every 8-17 ms).
        const val ENCODE_SLACK_NS = 6_000_000L
        // No camera frame for this long: the HAL is starting a lens.
        const val STALL_NS = 45_000_000L
        const val LEAD_WAIT_NS = 700_000_000L
        // Alignment: the copies it is measured on, when a measurement is trusted, and how long
        // the exposure/colour correction takes to fade.
        const val GAIN_NS = 700_000_000L
        const val MIN_GAIN = 0.6f
        const val MAX_GAIN = 1.6f
        const val SMALL_W = 180
        const val SMALL_H = 320
        val SMALL = Size(SMALL_W, SMALL_H)
        const val MIN_ALIGN_RESPONSE = 0.08
        const val MAX_ALIGN = 0.2f
        const val MATCH_TOLERANCE_NS = 2_000_000L
        const val MAX_FRAME_INFO = 64
        // Width of the held frame's soft edge where it is narrower than the picture (its texture units).
        const val HOLD_FEATHER = 0.12f
        const val MIN_FEATHER = 1e-4f

        // Layers are sampled at 0.5 + (uv - 0.5) * k with k = layer zoom / picture zoom. Base:
        // the camera frame, or during a lead the still frame. Over it, fading out after a lens
        // switch, the held frame, with a soft edge where it doesn't fill the picture.
        const val COMPOSITE_FRAGMENT = """#version 300 es
precision highp float;
in vec2 vTc;
uniform sampler2D uCur;
uniform sampler2D uHold;
uniform sampler2D uStill;
uniform float uMix;
uniform float uHoldK;
uniform float uStillK;
uniform bool uStillOnly;
uniform float uHoldFeather;
uniform vec2 uHoldShift;
uniform vec3 uGain;
uniform mat3 uOut;
out vec4 color;
void main() {
    vec2 uv = (uOut * vec3(vTc, 1.0)).xy;
    vec4 base = uStillOnly
        ? texture(uStill, clamp(0.5 + (uv - 0.5) * uStillK, 0.0, 1.0))
        : vec4(min(texture(uCur, uv).rgb * uGain, vec3(1.0)), 1.0);
    if (uMix >= 1.0) {
        color = base;
        return;
    }
    vec2 holdUv = 0.5 + (uv - uHoldShift - 0.5) * uHoldK;
    vec2 d = min(holdUv, 1.0 - holdUv);
    float edge = smoothstep(0.0, uHoldFeather, min(d.x, d.y));
    color = mix(base, texture(uHold, clamp(holdUv, 0.0, 1.0)), (1.0 - uMix) * edge);
}"""
    }
}
