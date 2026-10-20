package com.zeez.zecam.camera

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.ImageFormat
import android.hardware.camera2.CameraAccessException
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureFailure
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.ColorSpaceTransform
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.Image
import android.media.ImageReader
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import android.util.Range
import android.util.Size
import android.view.OrientationEventListener
import android.view.Surface
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.suspendCancellableCoroutine
import java.util.concurrent.Executor
import java.util.concurrent.atomic.AtomicReference
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlin.math.pow
import kotlin.math.roundToInt

class CameraController(context: Context) {

    data class Info(
        val cameraId: String,
        val hardwareLevel: String,
        val jpegSize: Size,
        val previewSize: Size,
        val rawSize: Size?,
        val videoSize: Size,
        val videoPreviewSize: Size,
    )

    enum class Mode { PHOTO, VIDEO }

    /** One shutter press. The caller owns [raw] and must close it (ImageSaver.saveDng does). */
    class CaptureOutput(
        val jpeg: ByteArray,
        val raw: Image?,
        val result: TotalCaptureResult,
        val orientationDegrees: Int,
    )

    /** What the camera is actually doing right now, as reported by the latest preview frame. */
    data class LiveValues(
        val iso: Int?,
        val exposureNs: Long?,
        val focusDiopters: Float?,
        val kelvin: Int?,
    )

    private val cameraManager = context.getSystemService(CameraManager::class.java)
    private val cameraThread = HandlerThread("CameraBackground").apply { start() }
    private val cameraHandler = Handler(cameraThread.looper)
    private val cameraExecutor = Executor { cameraHandler.post(it) }
    private val mainHandler = Handler(Looper.getMainLooper())

    private var device: CameraDevice? = null
    private var session: CameraCaptureSession? = null
    private var jpegReader: ImageReader? = null
    private var rawReader: ImageReader? = null
    private var previewSurface: Surface? = null
    private var recorderSurface: Surface? = null
    private var recording = false
    private var lensShadingMapSupported = false
    private var videoFpsRange: Range<Int>? = null

    private var settings = ManualSettings()
    var mode = Mode.PHOTO
        private set

    // Manual WB needs a colour matrix; reuse the one the camera chose while AWB was auto.
    @Volatile
    private var lastAutoTransform: ColorSpaceTransform? = null
    private var lastLivePostMs = 0L

    // Latest metered values from the preview, used as EV0 for exposure brackets.
    @Volatile
    private var lastIso: Int? = null
    @Volatile
    private var lastExposureNs: Long? = null
    @Volatile
    private var lastFocusDiopters: Float? = null

    var liveListener: ((LiveValues) -> Unit)? = null

    lateinit var cameraId: String
        private set
    lateinit var characteristics: CameraCharacteristics
        private set
    lateinit var capabilities: CameraCapabilities
        private set
    lateinit var info: Info
        private set

    /** Picks the main back camera and the capture/preview sizes; call before [open]. */
    fun selectBackCamera(): Info {
        val id = cameraManager.cameraIdList.first { id ->
            cameraManager.getCameraCharacteristics(id)
                .get(CameraCharacteristics.LENS_FACING) == CameraMetadata.LENS_FACING_BACK
        }
        val chars = cameraManager.getCameraCharacteristics(id)
        val map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)!!
        val jpegSize = CameraSizeUtils.largestSize(map.getOutputSizes(ImageFormat.JPEG))
        val previewSize = CameraSizeUtils.choosePreviewSize(map, jpegSize)
        val rawCapable = CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_RAW in
            (chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: IntArray(0))
        val rawSize = map.getOutputSizes(ImageFormat.RAW_SENSOR)
            ?.takeIf { rawCapable && it.isNotEmpty() }
            ?.let(CameraSizeUtils::largestSize)

        cameraId = id
        characteristics = chars
        capabilities = CameraCapabilities.from(chars)
        lensShadingMapSupported = chars.get(CameraCharacteristics.STATISTICS_INFO_AVAILABLE_LENS_SHADING_MAP_MODES)
            ?.contains(CameraMetadata.STATISTICS_LENS_SHADING_MAP_MODE_ON) == true
        videoFpsRange = chars.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
            ?.filter { it.upper == VIDEO_FPS }
            ?.maxByOrNull { it.lower }
        val videoSize = CameraSizeUtils.chooseVideoSize(map, VIDEO_FRAME_NS)
        val videoPreviewSize = CameraSizeUtils.choosePreviewSize(map, videoSize)
        info = Info(id, hardwareLevelName(chars), jpegSize, previewSize, rawSize, videoSize, videoPreviewSize)
        return info
    }

    /** Rotation the sensor image needs to appear upright for the given device orientation. */
    fun captureOrientation(deviceOrientation: Int): Int = jpegOrientation(deviceOrientation)

    @SuppressLint("MissingPermission")
    suspend fun open(): CameraDevice = suspendCancellableCoroutine { cont ->
        cameraManager.openCamera(cameraId, object : CameraDevice.StateCallback() {
            override fun onOpened(camera: CameraDevice) {
                if (cont.isActive) {
                    device = camera
                    cont.resume(camera)
                } else {
                    camera.close()
                }
            }

            override fun onDisconnected(camera: CameraDevice) {
                camera.close()
                if (device === camera) device = null
                if (cont.isActive) cont.resumeWithException(IllegalStateException("Kamera terputus"))
            }

            override fun onError(camera: CameraDevice, error: Int) {
                camera.close()
                if (device === camera) device = null
                if (cont.isActive) cont.resumeWithException(IllegalStateException("Camera error code $error"))
            }
        }, cameraHandler)
    }

    /** Photo session: preview + full-size JPEG (+ RAW when the sensor offers it). */
    suspend fun startPhotoSession(surface: Surface) {
        val camera = device ?: error("Kamera belum dibuka")
        val reader = ImageReader.newInstance(
            info.jpegSize.width, info.jpegSize.height, ImageFormat.JPEG, 4
        )
        jpegReader = reader
        val raw = info.rawSize?.let {
            ImageReader.newInstance(it.width, it.height, ImageFormat.RAW_SENSOR, 2)
        }
        rawReader = raw
        previewSurface = surface
        mode = Mode.PHOTO

        session = createSession(camera, listOfNotNull(surface, reader.surface, raw?.surface))
        submitPreviewRequest()
    }

    /**
     * Video session: preview + the encoder's persistent surface. Both stay configured; only
     * the repeating request's targets change when recording starts or stops.
     */
    suspend fun startVideoSession(surface: Surface, encoderSurface: Surface) {
        val camera = device ?: error("Kamera belum dibuka")
        previewSurface = surface
        recorderSurface = encoderSurface
        mode = Mode.VIDEO

        session = createSession(camera, listOf(surface, encoderSurface))
        submitPreviewRequest()
    }

    fun setRecording(enabled: Boolean) {
        recording = enabled
        submitPreviewRequest()
    }

    /** Applies new manual settings to the live preview without rebuilding the session. */
    fun applySettings(newSettings: ManualSettings) {
        settings = newSettings
        submitPreviewRequest()
    }

    private fun submitPreviewRequest() {
        val captureSession = session ?: return
        val surface = previewSurface ?: return
        try {
            val template = if (mode == Mode.VIDEO) CameraDevice.TEMPLATE_RECORD else CameraDevice.TEMPLATE_PREVIEW
            val request = buildRequest(captureSession.device, template, surface, repeating = true)
            if (mode == Mode.VIDEO && recording) recorderSurface?.let(request::addTarget)
            captureSession.setRepeatingRequest(request.build(), previewCallback, cameraHandler)
        } catch (e: CameraAccessException) {
            Log.w(TAG, "Preview request gagal", e)
        } catch (e: IllegalStateException) {
            Log.w(TAG, "Sesi sudah ditutup", e)
        }
    }

    private fun buildRequest(
        camera: CameraDevice,
        template: Int,
        target: Surface,
        repeating: Boolean = false,
    ): CaptureRequest.Builder =
        camera.createCaptureRequest(template).apply {
            addTarget(target)
            set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO)
            applyExposure(this)
            applyFocus(this)
            applyWhiteBalance(this)
            // HIGH_QUALITY may slow the frame rate, so photo preview shows FAST instead;
            // stills and video get exactly what the user chose.
            applyProcessing(this, previewOnly = repeating && mode == Mode.PHOTO)
        }

    private fun applyExposure(builder: CaptureRequest.Builder) {
        val s = settings
        val video = mode == Mode.VIDEO
        if (s.exposureAuto || !capabilities.manualExposure) {
            builder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
            if (video) videoFpsRange?.let { builder.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it) }
            return
        }
        builder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
        builder.set(CaptureRequest.SENSOR_SENSITIVITY, s.iso)
        if (video) {
            // Fixed frame duration keeps the encoder at a steady 30 fps.
            builder.set(CaptureRequest.SENSOR_EXPOSURE_TIME, minOf(s.exposureNs, VIDEO_FRAME_NS))
            builder.set(CaptureRequest.SENSOR_FRAME_DURATION, VIDEO_FRAME_NS)
        } else {
            builder.set(CaptureRequest.SENSOR_EXPOSURE_TIME, s.exposureNs)
            // Frame duration must cover the exposure; otherwise aim for ~30 fps preview.
            builder.set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(s.exposureNs, VIDEO_FRAME_NS))
        }
    }

    private fun applyProcessing(builder: CaptureRequest.Builder, previewOnly: Boolean) {
        val s = settings
        val nrModes = capabilities.noiseReductionModes
        if (s.noiseReductionMode in nrModes) {
            val fast = CaptureRequest.NOISE_REDUCTION_MODE_FAST
            val useFast = previewOnly && s.noiseReductionMode == CaptureRequest.NOISE_REDUCTION_MODE_HIGH_QUALITY &&
                fast in nrModes
            builder.set(CaptureRequest.NOISE_REDUCTION_MODE, if (useFast) fast else s.noiseReductionMode)
        }
        val edgeModes = capabilities.edgeModes
        if (s.edgeMode in edgeModes) {
            val fast = CaptureRequest.EDGE_MODE_FAST
            val useFast = previewOnly && s.edgeMode == CaptureRequest.EDGE_MODE_HIGH_QUALITY && fast in edgeModes
            builder.set(CaptureRequest.EDGE_MODE, if (useFast) fast else s.edgeMode)
        }
    }

    private fun applyFocus(builder: CaptureRequest.Builder) {
        val s = settings
        if (s.focusAuto || !capabilities.manualFocus) {
            val af = if (mode == Mode.VIDEO) {
                CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO
            } else {
                CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE
            }
            builder.set(CaptureRequest.CONTROL_AF_MODE, af)
            return
        }
        builder.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
        builder.set(CaptureRequest.LENS_FOCUS_DISTANCE, s.focusDiopters)
    }

    private fun applyWhiteBalance(builder: CaptureRequest.Builder) {
        val s = settings
        val wb = capabilities.whiteBalance
        if (s.wbAuto || wb == null) {
            builder.set(CaptureRequest.CONTROL_AWB_MODE, CaptureRequest.CONTROL_AWB_MODE_AUTO)
            return
        }
        builder.set(CaptureRequest.CONTROL_AWB_MODE, CaptureRequest.CONTROL_AWB_MODE_OFF)
        builder.set(
            CaptureRequest.COLOR_CORRECTION_MODE,
            CaptureRequest.COLOR_CORRECTION_MODE_TRANSFORM_MATRIX,
        )
        builder.set(CaptureRequest.COLOR_CORRECTION_GAINS, wb.gainsFor(s.wbKelvin))
        builder.set(CaptureRequest.COLOR_CORRECTION_TRANSFORM, lastAutoTransform ?: IDENTITY_TRANSFORM)
    }

    private val previewCallback = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(
            session: CameraCaptureSession,
            request: CaptureRequest,
            result: TotalCaptureResult,
        ) {
            if (result.get(CaptureResult.CONTROL_AWB_MODE) == CaptureResult.CONTROL_AWB_MODE_AUTO) {
                result.get(CaptureResult.COLOR_CORRECTION_TRANSFORM)?.let { lastAutoTransform = it }
            }
            lastIso = result.get(CaptureResult.SENSOR_SENSITIVITY)
            lastExposureNs = result.get(CaptureResult.SENSOR_EXPOSURE_TIME)
            lastFocusDiopters = result.get(CaptureResult.LENS_FOCUS_DISTANCE)

            val now = SystemClock.uptimeMillis()
            if (now - lastLivePostMs < LIVE_UPDATE_INTERVAL_MS) return
            lastLivePostMs = now

            val live = LiveValues(
                iso = result.get(CaptureResult.SENSOR_SENSITIVITY),
                exposureNs = result.get(CaptureResult.SENSOR_EXPOSURE_TIME),
                focusDiopters = result.get(CaptureResult.LENS_FOCUS_DISTANCE),
                kelvin = result.get(CaptureResult.COLOR_CORRECTION_GAINS)?.let {
                    capabilities.whiteBalance?.estimateKelvin(it)
                },
            )
            mainHandler.post { liveListener?.invoke(live) }
        }
    }

    private suspend fun createSession(
        camera: CameraDevice,
        targets: List<Surface>,
    ): CameraCaptureSession = suspendCancellableCoroutine { cont ->
        val callback = object : CameraCaptureSession.StateCallback() {
            override fun onConfigured(session: CameraCaptureSession) {
                if (cont.isActive) cont.resume(session) else session.close()
            }

            override fun onConfigureFailed(session: CameraCaptureSession) {
                if (cont.isActive) {
                    cont.resumeWithException(IllegalStateException("Konfigurasi sesi kamera gagal"))
                }
            }
        }

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val config = SessionConfiguration(
                SessionConfiguration.SESSION_REGULAR,
                targets.map { OutputConfiguration(it) },
                cameraExecutor,
                callback,
            )
            camera.createCaptureSession(config)
        } else {
            @Suppress("DEPRECATION")
            camera.createCaptureSession(targets, callback, cameraHandler)
        }
    }

    /**
     * Captures one still with the current (auto or manual) settings. With [withRaw], the same
     * exposure also lands in the RAW reader, paired with the capture result DngCreator needs.
     * Only one capture may be in flight at a time.
     */
    suspend fun capture(deviceOrientation: Int, withRaw: Boolean): CaptureOutput {
        val captureSession = session ?: error("Sesi kamera belum siap")
        val jpeg = jpegReader ?: error("JPEG reader belum siap")
        val raw = rawReader.takeIf { withRaw }
        drain(jpeg)
        raw?.let(::drain)

        val jpegDeferred = CompletableDeferred<ByteArray>()
        val rawDeferred = raw?.let { CompletableDeferred<Unit>() }
        val rawImage = AtomicReference<Image?>(null)
        val resultDeferred = CompletableDeferred<TotalCaptureResult>()

        jpeg.setOnImageAvailableListener({ r ->
            val image = r.acquireNextImage() ?: return@setOnImageAvailableListener
            r.setOnImageAvailableListener(null, null)
            try {
                val buffer = image.planes[0].buffer
                jpegDeferred.complete(ByteArray(buffer.remaining()).also { buffer.get(it) })
            } finally {
                image.close()
            }
        }, cameraHandler)

        raw?.setOnImageAvailableListener({ r ->
            val image = r.acquireNextImage() ?: return@setOnImageAvailableListener
            r.setOnImageAvailableListener(null, null)
            rawImage.set(image)
            rawDeferred?.complete(Unit)
        }, cameraHandler)

        val orientation = jpegOrientation(deviceOrientation)
        val request = buildRequest(
            captureSession.device, CameraDevice.TEMPLATE_STILL_CAPTURE, jpeg.surface
        ).apply {
            set(CaptureRequest.JPEG_ORIENTATION, orientation)
            set(CaptureRequest.JPEG_QUALITY, 95.toByte())
            if (raw != null) {
                addTarget(raw.surface)
                // Lets DngCreator embed the lens-shading gain map, otherwise the DNG vignettes.
                if (lensShadingMapSupported) {
                    set(
                        CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE,
                        CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE_ON,
                    )
                }
            }
        }.build()

        val failAll = { cause: Exception ->
            resultDeferred.completeExceptionally(cause)
            jpegDeferred.completeExceptionally(cause)
            rawDeferred?.completeExceptionally(cause)
        }

        captureSession.capture(request, object : CameraCaptureSession.CaptureCallback() {
            override fun onCaptureCompleted(
                session: CameraCaptureSession,
                request: CaptureRequest,
                result: TotalCaptureResult,
            ) {
                resultDeferred.complete(result)
            }

            override fun onCaptureFailed(
                session: CameraCaptureSession,
                request: CaptureRequest,
                failure: CaptureFailure,
            ) {
                failAll(IllegalStateException("Capture gagal (reason ${failure.reason})"))
            }

            override fun onCaptureBufferLost(
                session: CameraCaptureSession,
                request: CaptureRequest,
                target: Surface,
                frameNumber: Long,
            ) {
                failAll(IllegalStateException("Buffer capture hilang"))
            }
        }, cameraHandler)

        try {
            val result = resultDeferred.await()
            val jpegBytes = jpegDeferred.await()
            rawDeferred?.await()
            return CaptureOutput(jpegBytes, rawImage.getAndSet(null), result, orientation)
        } catch (e: Throwable) {
            jpeg.setOnImageAvailableListener(null, null)
            raw?.setOnImageAvailableListener(null, null)
            rawImage.getAndSet(null)?.close()
            throw e
        }
    }

    /**
     * Fires one burst of JPEGs, each [evSteps] stops away from the current exposure, with focus
     * and white balance held fixed so the frames only differ in brightness. Returns the JPEG
     * bytes in [evSteps] order.
     *
     * [maxShutterNs] caps every frame's shutter (ISO makes up the difference). [ispProcessingOff]
     * turns off the ISP's noise reduction and sharpening, for pipelines that merge frames
     * themselves and need the fine detail those stages smear.
     */
    suspend fun captureBracket(
        deviceOrientation: Int,
        evSteps: List<Float>,
        maxShutterNs: Long? = null,
        ispProcessingOff: Boolean = false,
        jpegQuality: Int = 95,
    ): List<ByteArray> {
        val captureSession = session ?: error("Sesi kamera belum siap")
        val jpeg = jpegReader ?: error("JPEG reader belum siap")
        check(capabilities.manualExposure) { "Kamera tidak mendukung exposure manual" }
        val s = settings
        val baseIso = if (s.exposureAuto) lastIso ?: error("Exposure belum terukur") else s.iso
        val baseNs = if (s.exposureAuto) lastExposureNs ?: error("Exposure belum terukur") else s.exposureNs
        val focus = if (s.focusAuto) lastFocusDiopters else null
        val orientation = jpegOrientation(deviceOrientation)
        drain(jpeg)

        val requests = evSteps.map { ev ->
            val (iso, ns) = bracketExposure(baseIso, baseNs, ev, maxShutterNs)
            buildRequest(captureSession.device, CameraDevice.TEMPLATE_STILL_CAPTURE, jpeg.surface).apply {
                set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
                set(CaptureRequest.SENSOR_SENSITIVITY, iso)
                set(CaptureRequest.SENSOR_EXPOSURE_TIME, ns)
                set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(ns, VIDEO_FRAME_NS))
                if (focus != null && capabilities.manualFocus) {
                    set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
                    set(CaptureRequest.LENS_FOCUS_DISTANCE, focus)
                }
                if (s.wbAuto) set(CaptureRequest.CONTROL_AWB_LOCK, true)
                if (ispProcessingOff) {
                    if (CaptureRequest.NOISE_REDUCTION_MODE_OFF in capabilities.noiseReductionModes) {
                        set(CaptureRequest.NOISE_REDUCTION_MODE, CaptureRequest.NOISE_REDUCTION_MODE_OFF)
                    }
                    if (CaptureRequest.EDGE_MODE_OFF in capabilities.edgeModes) {
                        set(CaptureRequest.EDGE_MODE, CaptureRequest.EDGE_MODE_OFF)
                    }
                }
                set(CaptureRequest.JPEG_ORIENTATION, orientation)
                set(CaptureRequest.JPEG_QUALITY, jpegQuality.toByte())
            }.build()
        }

        val frames = ArrayList<ByteArray>(evSteps.size)
        val done = CompletableDeferred<List<ByteArray>>()
        jpeg.setOnImageAvailableListener({ r ->
            val image = r.acquireNextImage() ?: return@setOnImageAvailableListener
            try {
                val buffer = image.planes[0].buffer
                frames += ByteArray(buffer.remaining()).also { buffer.get(it) }
            } finally {
                image.close()
            }
            if (frames.size == evSteps.size) {
                r.setOnImageAvailableListener(null, null)
                done.complete(frames)
            }
        }, cameraHandler)

        captureSession.captureBurst(requests, object : CameraCaptureSession.CaptureCallback() {
            override fun onCaptureCompleted(
                session: CameraCaptureSession,
                request: CaptureRequest,
                result: TotalCaptureResult,
            ) {
                Log.d(
                    TAG,
                    "Bracket frame: ISO ${result.get(CaptureResult.SENSOR_SENSITIVITY)} " +
                        "exp ${result.get(CaptureResult.SENSOR_EXPOSURE_TIME)} ns " +
                        "(requested ISO ${request.get(CaptureRequest.SENSOR_SENSITIVITY)} " +
                        "exp ${request.get(CaptureRequest.SENSOR_EXPOSURE_TIME)} ns)",
                )
            }

            override fun onCaptureFailed(
                session: CameraCaptureSession,
                request: CaptureRequest,
                failure: CaptureFailure,
            ) {
                done.completeExceptionally(IllegalStateException("Bracket gagal (reason ${failure.reason})"))
            }
        }, cameraHandler)

        try {
            return done.await()
        } catch (e: Throwable) {
            jpeg.setOnImageAvailableListener(null, null)
            throw e
        }
    }

    /**
     * ISO/shutter pair for [ev] stops from the base exposure. Brighter frames are capped at
     * MAX_BRACKET_NS (or the base shutter, if longer) and make up the rest with ISO, so a
     * handheld bracket doesn't smear. [capNs], when given, overrides that cap for every frame.
     */
    private fun bracketExposure(baseIso: Int, baseNs: Long, ev: Float, capNs: Long?): Pair<Int, Long> {
        val isoRange = capabilities.isoRange!!
        val nsRange = capabilities.exposureRangeNs!!
        val target = baseIso.toDouble() * baseNs * 2.0.pow(ev.toDouble())
        val maxNs = (capNs ?: maxOf(baseNs, MAX_BRACKET_NS)).coerceIn(nsRange.lower, nsRange.upper)
        var iso = baseIso.coerceIn(isoRange.lower, isoRange.upper)
        var ns = (target / iso).toLong()
        if (ns > maxNs || ns < nsRange.lower) {
            ns = ns.coerceIn(nsRange.lower, maxNs)
            iso = (target / ns).roundToInt().coerceIn(isoRange.lower, isoRange.upper)
        }
        return iso to ns
    }

    private fun drain(reader: ImageReader) {
        while (true) {
            reader.acquireNextImage()?.close() ?: break
        }
    }

    private fun jpegOrientation(deviceOrientation: Int): Int {
        val sensorOrientation = characteristics.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0
        if (deviceOrientation == OrientationEventListener.ORIENTATION_UNKNOWN) return sensorOrientation
        var rotation = (deviceOrientation + 45) / 90 * 90
        val front = characteristics.get(CameraCharacteristics.LENS_FACING) ==
            CameraMetadata.LENS_FACING_FRONT
        if (front) rotation = -rotation
        return (sensorOrientation + rotation + 360) % 360
    }

    fun close() {
        session?.close()
        session = null
        device?.close()
        device = null
        jpegReader?.close()
        jpegReader = null
        rawReader?.close()
        rawReader = null
        previewSurface = null
        recorderSurface = null
        recording = false
    }

    fun release() {
        close()
        cameraThread.quitSafely()
    }

    private fun hardwareLevelName(chars: CameraCharacteristics): String =
        when (chars.get(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL)) {
            CameraMetadata.INFO_SUPPORTED_HARDWARE_LEVEL_LEGACY -> "LEGACY"
            CameraMetadata.INFO_SUPPORTED_HARDWARE_LEVEL_LIMITED -> "LIMITED"
            CameraMetadata.INFO_SUPPORTED_HARDWARE_LEVEL_FULL -> "FULL"
            CameraMetadata.INFO_SUPPORTED_HARDWARE_LEVEL_3 -> "LEVEL_3"
            CameraMetadata.INFO_SUPPORTED_HARDWARE_LEVEL_EXTERNAL -> "EXTERNAL"
            else -> "UNKNOWN"
        }

    companion object {
        const val VIDEO_FPS = 30
        const val VIDEO_FRAME_NS = 1_000_000_000L / VIDEO_FPS
        private const val TAG = "zeMaster"
        private const val LIVE_UPDATE_INTERVAL_MS = 150L
        private const val MAX_BRACKET_NS = 125_000_000L
        private val IDENTITY_TRANSFORM = ColorSpaceTransform(
            intArrayOf(1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1)
        )
    }
}
