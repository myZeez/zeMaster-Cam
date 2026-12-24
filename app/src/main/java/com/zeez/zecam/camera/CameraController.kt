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
import android.hardware.camera2.params.DynamicRangeProfiles
import android.hardware.camera2.params.MeteringRectangle
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.Image
import android.media.ImageReader
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.Process
import android.os.SystemClock
import android.util.Log
import android.util.Range
import android.util.Size
import android.view.OrientationEventListener
import android.view.Surface
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import java.util.concurrent.Executor
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlin.math.pow
import kotlin.math.roundToInt

class CameraController(context: Context) {

    data class Info(
        val lens: Lens,
        val hardwareLevel: String,
        val jpegSize: Size,
        val previewSize: Size,
        /** Only in lens mode (RAW on); zoom mode has no RAW stream. */
        val rawSize: Size?,
        /** Whether this camera can shoot RAW at all (in lens mode). */
        val rawSupported: Boolean,
        val videoSize: Size,
        val videoPreviewSize: Size,
        /** Frame rate video will actually run at (60 only where the sensor supports it). */
        val videoFps: Int,
        /** Continuous zoom range in zoom mode; null in lens mode. */
        val zoomRange: Range<Float>?,
        val stabilization: Stabilization,
        /** Video runs on the vendor video camera (60 fps on every back lens). */
        val vendorVideo: Boolean,
        /** True when both sensor (Camera2 HLG10) and hardware encoder (HEVC Main10) support 10-bit HDR. */
        val hlg10Supported: Boolean,
        /** Live runtime capabilities probed from this sensor's CameraCharacteristics. */
        val sensorCaps: HardwareCapabilities.CameraSensorCaps,
    )

    /** What [select] could switch on for the camera in use. */
    data class Stabilization(val optical: Boolean, val electronic: Boolean)

    enum class Mode { PHOTO, VIDEO }

    enum class FlashMode { OFF, AUTO, ON }

    /** One shutter press. The caller owns [raw] and must close it (ImageSaver.saveDng does). */
    class CaptureOutput(
        val jpeg: ByteArray,
        val raw: Image?,
        /** Metadata of the lens that took the shot (the physical camera's, for UW/tele). */
        val result: CaptureResult,
        val orientationDegrees: Int,
    )

    /** What the camera is actually doing right now, as reported by the latest preview frame. */
    data class LiveValues(
        val iso: Int?,
        val exposureNs: Long?,
        val focusDiopters: Float?,
        val kelvin: Int?,
        /** For UW/tele video via zoom ratio: the physical camera the HAL is actually using. */
        val activePhysicalId: String?,
    )

    private val cameraManager = context.getSystemService(CameraManager::class.java)
    val hardwareSystem: HardwareCapabilities.SystemInfo = HardwareCapabilities.system(context)
    private val runtimeNoHwEisCameraIds = java.util.Collections.synchronizedSet(mutableSetOf<String>())

    @Volatile
    var lenses: List<Lens> = Lens.discover(cameraManager)
        private set

    /** Live-probed max 60fps video width for the main back camera (0 if 60fps unsupported). */
    @Volatile
    var mainBack60FpsMaxWidth: Int = 0
        private set

    /** Hardware-adaptive 60fps cap (2K on flagship, 1080p on midrange, 720p fallback). */
    @Volatile
    var universalHighFpsMaxWidth: Int = 0
        private set

    /** Physical ID of the Ultra-Wide child behind the primary logical back camera, if any. */
    @Volatile
    var ultraWidePhysicalId: String? = null
        private set

    /**
     * True when the primary logical back camera can zoom into its optical Ultra-Wide (<1x) sensor
     * at 60fps (via logical multi-camera physical UW child OR HAL zoom-ratio UW < 0.92x).
     */
    @Volatile
    var ultraWide60FpsSupported: Boolean = false
        private set

    /** Live-probed max 60fps width on the physical Ultra-Wide child (0 if unsupported). */
    @Volatile
    var ultraWide60FpsMaxWidth: Int = 0
        private set

    /** True when a standalone auxiliary Ultra-Wide camera ID (separate from main) supports 60fps. */
    @Volatile
    var standaloneUw60FpsSupported: Boolean = false
        private set

    /** The main back lens's physical camera (the logical camera's member that is no other lens). */
    @Volatile
    var mainPhysicalId: String? = null
        private set

    init {
        refreshHardwareCapabilities()
    }

    /**
     * Re-probes all Camera2 lenses, physical multi-camera children, zoom-ratio ranges, and 60fps
     * capabilities. Must be called again right after runtime CAMERA permission is granted on a
     * fresh install (Android hides physicalCameraIds & vendor tags prior to CAMERA permission).
     */
    fun refreshHardwareCapabilities(): List<Lens> {
        val discovered = Lens.discover(cameraManager)
        lenses = discovered
        val mainLens = discovered.firstOrNull { !it.front && it.key == "main" }
            ?: discovered.firstOrNull { !it.front }
        val mainId = mainLens?.cameraId ?: "0"
        val sensorMax60 = runCatching {
            val c = cameraManager.getCameraCharacteristics(mainId)
            HardwareCapabilities.probeCamera(mainId, c).max60FpsWidth
        }.getOrDefault(0)
        mainBack60FpsMaxWidth = sensorMax60
        universalHighFpsMaxWidth = when {
            sensorMax60 < 1280 -> 0
            hardwareSystem.tier == HardwareCapabilities.SocTier.FLAGSHIP && sensorMax60 >= 2560 -> 2560
            hardwareSystem.tier != HardwareCapabilities.SocTier.ENTRY && sensorMax60 >= 1920 -> 1920
            else -> 1280
        }
        val uwLogicalChild = discovered.firstOrNull {
            !it.front && it.cameraId == mainId && it.zoomFactor < 0.95f && it.physicalId != null
        }?.physicalId
        ultraWidePhysicalId = uwLogicalChild

        mainPhysicalId = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P && mainLens != null) {
            val others = discovered.mapNotNull { it.physicalId }.toSet()
            runCatching {
                cameraManager.getCameraCharacteristics(mainLens.cameraId)
                    .physicalCameraIds.firstOrNull { it !in others }
            }.getOrNull()
        } else {
            null
        }

        var uw60MaxW = 0
        ultraWide60FpsSupported = runCatching {
            val backChars = cameraManager.getCameraCharacteristics(mainId)
            val range = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                backChars.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE)
            } else {
                null
            }
            if (range == null || range.lower >= 0.95f) {
                false
            } else if (uwLogicalChild != null) {
                val uwChars = cameraManager.getCameraCharacteristics(uwLogicalChild)
                val uwMax60 = HardwareCapabilities.probeCamera(uwLogicalChild, uwChars).max60FpsWidth
                uw60MaxW = uwMax60
                // Accept either explicit physical-child 60fps OR parent logical 60fps on non-MTK
                // HALs (Snapdragon/Exynos/Tensor often advertise 60fps on the logical parent only).
                uwMax60 >= 1280 || (sensorMax60 >= 1280 && uwChars.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES).orEmpty().any { it.upper >= 60 })
            } else {
                // Zoom-ratio-driven logical UW (hidden physicalCameraIds): supported when logical main does 60fps.
                uw60MaxW = sensorMax60
                sensorMax60 >= 1280
            }
        }.getOrDefault(false)
        ultraWide60FpsMaxWidth = uw60MaxW

        val separateUw = discovered.firstOrNull { !it.front && it.cameraId != mainId && it.zoomFactor < 0.95f }
        standaloneUw60FpsSupported = if (separateUw != null) {
            runCatching {
                val c = cameraManager.getCameraCharacteristics(separateUw.cameraId)
                HardwareCapabilities.probeCamera(separateUw.cameraId, c).max60FpsWidth >= 1280
            }.getOrDefault(false)
        } else {
            false
        }
        return discovered
    }

    fun markNoHwEisCamera(cameraId: String) {
        runtimeNoHwEisCameraIds.add(cameraId)
    }

    fun isNoHwEisCamera(cameraId: String): Boolean =
        cameraId in DeviceProfile.current.noHwEisCameraIds || cameraId in runtimeNoHwEisCameraIds

    fun supports60FpsVideo(): Boolean =
        mainBack60FpsMaxWidth >= 1280

    /** Best 16:9 video size up to [maxWidth] that [physicalId] supports at [fps] (e.g. 1080p60 UW + 2K60 Main). */
    fun maxVideoSizeForPhysical(physicalId: String, fps: Int, maxWidth: Int): Size = runCatching {
        val c = cameraManager.getCameraCharacteristics(physicalId)
        val map = c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP) ?: return@runCatching Size(1920, 1080)
        val caps = HardwareCapabilities.probeCamera(physicalId, c)
        val capW = if (fps >= HIGH_VIDEO_FPS && caps.max60FpsWidth >= 1280) {
            minOf(maxWidth, caps.max60FpsWidth)
        } else {
            minOf(maxWidth, VIDEO_MAX_WIDTH)
        }
        val queryNs = if (fps >= HIGH_VIDEO_FPS && caps.max60FpsWidth > VIDEO_MAX_WIDTH) {
            1_000_000_000L / DEFAULT_VIDEO_FPS
        } else {
            1_000_000_000L / fps.coerceAtLeast(1)
        }
        CameraSizeUtils.chooseVideoSize(map, queryNs, capW)
    }.getOrDefault(Size(minOf(maxWidth, VIDEO_MAX_WIDTH), minOf(maxWidth, VIDEO_MAX_WIDTH) * 9 / 16))

    fun effectiveHighFpsMaxWidth(): Int =
        if (DeviceProfile.current.id == DeviceProfile.Id.UNIVERSAL) {
            universalHighFpsMaxWidth.coerceAtLeast(1280)
        } else {
            maxOf(DeviceProfile.current.highFpsVideoMaxWidth, minOf(mainBack60FpsMaxWidth, 1920)).coerceAtLeast(1280)
        }

    private val cameraThread = HandlerThread("CameraBackground", Process.THREAD_PRIORITY_DISPLAY).apply { start() }
    val cameraThreadTid: Int
        get() = cameraThread.threadId
    private val cameraHandler = Handler(cameraThread.looper)
    private val cameraExecutor = Executor { cameraHandler.post(it) }
    private val mainHandler = Handler(Looper.getMainLooper())
    private val previewSubmitPending = AtomicBoolean(false)
    private val coalescedPreviewSubmit = Runnable {
        previewSubmitPending.set(false)
        submitPreviewRequest()
    }

    // Cleared from the camera thread when the device is lost, read on the main thread.
    @Volatile
    private var device: CameraDevice? = null
    @Volatile
    private var session: CameraCaptureSession? = null
    private var jpegReader: ImageReader? = null
    private var rawReader: ImageReader? = null
    private var previewSurface: Surface? = null
    private var recorderSurface: Surface? = null
    // Further outputs every request targets (the second lens of a dual session).
    private var extraTargets: List<Surface> = emptyList()
    // Two physical lenses streaming for the GPU: the HAL is kept at 1x, the zoom is drawn.
    private var dualSession = false
    private var recording = false
    private var lensShadingMapSupported = false
    private var videoFpsRange: Range<Int>? = null
    private var videoFrameNs = 1_000_000_000L / 30
    private var oisSupported = false
    // Standard EIS mode for public-camera video, null = off. Never used on the vendor camera:
    // any CONTROL_VIDEO_STABILIZATION_MODE there makes Xiaomi's HAL reconfigure as 0x9200 and abort.
    private var eisMode: Int? = null
    private var antibandingMode: Int? = null

    /** Video stabilisation (EIS) on/off; takes effect at the next [select]. */
    var videoStabilizationEnabled = true

    /**
     * True while software 3D Quaternion Gyro EIS is actively stabilizing the video stream
     * (e.g. dual physical streams). Disables hardware OIS so the lens stays rigidly locked
     * to the chassis and the 400 Hz motherboard gyro matches sensor motion 1.000 : 1.000.
     */
    @Volatile
    var softwareGyroEisActive = false
        private set

    /** Calibrated normalized vertical focal length (f_mm / sensorWidthMm) for 1x portrait video. */
    var opticalFocalV1x = 0.6578f
        private set

    /** Hardware Video HDR (VHDR) + NPU Video AINR on/off; takes effect at the next [select]. */
    var videoHdrEnabled = false

    /** AI Enhance (hardware depurple / in-sensor zoom photo hints); safe per-request still keys. */
    @Volatile
    var aiEnhanceEnabled = true

    /** Set true if the HAL refuses hardware VHDR/AINR vendor session keys so we fall back to GPU HDR. */
    var hwVideoHdrRefused = false

    /** Set true if MediaTek HFPS 60fps vendor session key is refused so we fall back cleanly to 30fps. */
    var hfpsRefused = false

    /** Set true if the HAL refuses 10-bit HLG10 session configuration so we fall back to 8-bit GPU HDR. */
    var hlg10Refused = false

    /** True while the active video session is streaming native 10-bit HLG10 (BT.2020 HLG) from the sensor. */
    var hlg10Active = false
        private set

    /** Whether the current video session requested MediaTek HFPS 60fps mode. */
    var hfps60Requested = false
        private set

    /** Whether the current video session requested hardware VHDR / NPU AINR vendor keys. */
    var hwVhdrRequested = false
        private set
    var hwAinrRequested = false
        private set

    /** Optional live telemetry sink updated on every preview frame (zero allocation). */
    var telemetry: VideoTelemetry? = null

    /**
     * Per preview frame (camera thread): primary human face detected by MediaTek hardware FD
     * in normalized sensor active-array coordinates (0..1), or detected=false if none.
     */
    var faceListener: ((detected: Boolean, cx: Float, cy: Float, rx: Float, ry: Float) -> Unit)? = null

    private var vhdrResultKey: CaptureResult.Key<IntArray>? = null
    private var lastLoggedVhdrResult: Int = -1
    private var faceDetectMode: Int = CameraMetadata.STATISTICS_FACE_DETECT_MODE_OFF
    private var activeArrayWidth = 1f
    private var activeArrayHeight = 1f
    private var maxAfRegions = 0
    private var maxAeRegions = 0
    @Volatile
    private var tapMeteringRect: MeteringRectangle? = null
    private val clearTapFocus = Runnable {
        tapMeteringRect = null
        if (device != null && session != null) submitPreviewRequest()
    }

    // Camera actually opened: the lens's own, or the vendor video camera (see VENDOR_VIDEO_CAMERA_ID).
    // Note: in dim light the HAL shows a main-lens crop instead of the tele there (f/3.0 can't keep
    // up at 1/60 s). Xiaomi's teleFallback keys force the tele but then crop it by the zoom ratio
    // again (5x reads as ~25x), so they are deliberately not used.
    private var openCameraId = "0"
    private var vendorSession = false
    // Vendor session keys (EIS, HFPS) applied identically to sessionParameters + requests.
    private var vendorKeys: List<VendorKey> = emptyList()
    // MediaTek hardware ISP 3D Temporal Noise Reduction (per-request key, zero GPU cost).
    private var mtk3dnrKey: VendorKey? = null
    // Safe per-request Xiaomi photo ISP quality hints (hardware depurple + 50MP in-sensor zoom).
    private var photoIspKeys: List<VendorKey> = emptyList()

    private class VendorKey(val name: String, val apply: (CaptureRequest.Builder) -> Unit)

    private val vendorVideoAvailable: Boolean by lazy {
        runCatching {
            val c = cameraManager.getCameraCharacteristics(VENDOR_VIDEO_CAMERA_ID)
            c.get(CameraCharacteristics.LENS_FACING) == CameraMetadata.LENS_FACING_BACK &&
                c.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES).orEmpty()
                    .any { it.lower == HIGH_VIDEO_FPS && it.upper == HIGH_VIDEO_FPS }
        }.getOrDefault(false)
    }

    private var settings = ManualSettings()
    // Extra negative EV steps applied automatically in video HDR mode (ETTR highlight protection)
    // when exposure is in Auto; the GPU local tone mapper restores shadows by the matching amount.
    @Volatile
    private var hdrAutoEvSteps = 0
    @Volatile
    var flashAvailable: Boolean = false
        private set
    @Volatile
    var flashMode: FlashMode = FlashMode.OFF
        private set
    @Volatile
    var videoTorchEnabled: Boolean = false
        private set
    var mode = Mode.PHOTO
        private set

    // Manual WB needs a colour matrix; reuse the one the camera chose while AWB was auto.
    @Volatile
    private var lastAutoTransform: ColorSpaceTransform? = null
    private var lastLivePostMs = 0L
    // Physical camera the outputs are bound to (UW/tele in lens mode); null = the opened camera.
    private var streamPhysicalId: String? = null
    // Zoom ratio in zoom mode; the HAL switches lenses itself as it changes. Null in lens mode.
    @Volatile
    private var zoomRatio: Float? = null
    @Volatile
    private var lastActivePhysicalId: String? = null

    @Volatile
    private var physicalResultLogged = false
    @Volatile
    private var stabResultLogged = false
    private var failedFrames = 0

    // Latest metered values from the preview, used as EV0 for exposure brackets.
    @Volatile
    private var lastIso: Int? = null
    @Volatile
    private var lastExposureNs: Long? = null
    @Volatile
    private var lastFocusDiopters: Float? = null

    var liveListener: ((LiveValues) -> Unit)? = null

    /** Called on the main thread when an open camera is lost (error or disconnect). */
    var deviceLostListener: ((String) -> Unit)? = null

    /** Per preview frame, on the camera thread: sensor timestamp, active physical lens, zoom. */
    var frameInfoListener: ((timestampNs: Long, physicalId: String?, zoom: Float?) -> Unit)? = null

    lateinit var lens: Lens
        private set
    /** Characteristics of the lens actually in use (the physical camera's, for UW/tele). */
    lateinit var characteristics: CameraCharacteristics
        private set
    lateinit var capabilities: CameraCapabilities
        private set
    lateinit var info: Info
        private set

    val isHlg10Supported: Boolean
        get() = ::info.isInitialized && info.hlg10Supported

    /**
     * Picks the camera and its sizes; call before [open].
     *
     * Zoom mode (default): the opened camera (logical back, or front) is driven by
     * CONTROL_ZOOM_RATIO, and the HAL switches between UW/main/tele itself, seamlessly, with
     * its own per-lens tuning. No RAW stream: a logical RAW can't follow the lens switches.
     *
     * Lens mode ([lensMode], for RAW): UW/tele stream straight from that physical camera so the
     * DNG is guaranteed to be that lens; zoom is off. Photo only: this MediaTek HAL feeds a video
     * encoder just one frame from a physical stream, then stalls the pipeline.
     *
     * Back-camera 60 fps [video] runs on the vendor video camera when this phone has it: through
     * the public camera, Xiaomi keeps UW and tele at 30 fps (and the HAL aborts if pushed to 60).
     *
     * [videoFps] 60 is used only where the camera supports it.
     */
    fun select(
        selected: Lens,
        lensMode: Boolean,
        video: Boolean,
        videoFps: Int,
        initialZoom: Float? = null,
        allowVendorVideo: Boolean = true,
        preferPreviewEis: Boolean = false,
        disableHwEis: Boolean = false,
        maxVideoWidthOverride: Int? = null,
    ): Info {
        streamPhysicalId = if (lensMode) selected.physicalId else null
        // 0x8004 is only the 60 fps vendor mode; skipped when single-lens 60fps uses Device 0 + GPU HDR.
        vendorSession = allowVendorVideo && video && videoFps == HIGH_VIDEO_FPS && !lensMode && !selected.front &&
            vendorVideoAvailable && Build.VERSION.SDK_INT >= Build.VERSION_CODES.R
        openCameraId = if (vendorSession) VENDOR_VIDEO_CAMERA_ID else selected.cameraId
        val chars = cameraManager.getCameraCharacteristics(streamPhysicalId ?: openCameraId)
        val map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)!!
        val vendorEis = if (vendorSession && videoStabilizationEnabled) vendorEisKeys(chars) else emptyList()
        // MediaTek vendor VHDR/AINR session keys abort camerahalserver (code 4) at 60 fps and
        // report vhdrResult=0 on dual physical streams; GPU Smart HDR + ETTR + TNR handles video HDR.
        hwVhdrRequested = false
        hwAinrRequested = false
        vendorKeys = vendorEis
        val mtk3dnrModes = charIntArray(chars, VENDOR_AVAILABLE_3DNR_MODES)
        mtk3dnrKey = if (mtk3dnrModes != null && 1 in mtk3dnrModes) intKey(chars, VENDOR_3DNR_MODE, 1) else null
        photoIspKeys = if (!video) {
            listOfNotNull(
                byteKey(chars, VENDOR_XIAOMI_DEPURPLE, 1),
                intKey(chars, VENDOR_XIAOMI_INSENSORZOOM_DISABLE, 0),
            )
        } else {
            emptyList()
        }
        vhdrResultKey = findResultIntKey(chars, VENDOR_VHDR_RESULT)
        lastLoggedVhdrResult = -1
        telemetry?.apply {
            vhdrRequested = hwVhdrRequested
            ainrRequested = hwAinrRequested
            vhdrResult = 0
        }

        val zoomRange = if (!lensMode && Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            chars.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE)?.takeIf { it.upper > it.lower }?.let { range ->
                if (!vendorSession) return@let range
                // The vendor camera zooms to 100x; keep the public camera's (photo) limit.
                val publicUpper = cameraManager.getCameraCharacteristics(selected.cameraId)
                    .get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE)?.upper ?: range.upper
                Range(range.lower, minOf(range.upper, publicUpper))
            }
        } else {
            null
        }
        zoomRatio = zoomRange?.let { range -> (initialZoom ?: presetZoom(selected, range)).coerceIn(range.lower, range.upper) }
        lastActivePhysicalId = null

        val jpegSize = CameraSizeUtils.largestSize(map.getOutputSizes(ImageFormat.JPEG))
        val previewSize = CameraSizeUtils.choosePreviewSize(map, jpegSize)
        val rawCapable = CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_RAW in
            (chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: IntArray(0))
        val rawSize = map.getOutputSizes(ImageFormat.RAW_SENSOR)
            ?.takeIf { lensMode && rawCapable && it.isNotEmpty() }
            ?.let(CameraSizeUtils::largestSize)

        lens = selected
        physicalResultLogged = false
        stabResultLogged = false
        characteristics = chars
        capabilities = CameraCapabilities.from(chars)
        lensShadingMapSupported = chars.get(CameraCharacteristics.STATISTICS_INFO_AVAILABLE_LENS_SHADING_MAP_MODES)
            ?.contains(CameraMetadata.STATISTICS_LENS_SHADING_MAP_MODE_ON) == true
        val faceModes = chars.get(CameraCharacteristics.STATISTICS_INFO_AVAILABLE_FACE_DETECT_MODES) ?: IntArray(0)
        faceDetectMode = when {
            CameraMetadata.STATISTICS_FACE_DETECT_MODE_SIMPLE in faceModes -> CameraMetadata.STATISTICS_FACE_DETECT_MODE_SIMPLE
            CameraMetadata.STATISTICS_FACE_DETECT_MODE_FULL in faceModes -> CameraMetadata.STATISTICS_FACE_DETECT_MODE_FULL
            else -> CameraMetadata.STATISTICS_FACE_DETECT_MODE_OFF
        }
        chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)?.let { rect ->
            activeArrayWidth = rect.width().coerceAtLeast(1).toFloat()
            activeArrayHeight = rect.height().coerceAtLeast(1).toFloat()
        }
        maxAfRegions = chars.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AF) ?: 0
        maxAeRegions = chars.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AE) ?: 0
        tapMeteringRect = null
        cameraHandler.removeCallbacks(clearTapFocus)
        val physSize = chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
        flashAvailable = chars.get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true
        val focalMm = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull()
        if (physSize != null && focalMm != null && physSize.width > 0.5f && focalMm > 0.5f) {
            opticalFocalV1x = (focalMm / physSize.width).coerceIn(0.30f, 2.5f)
        }

        val sensorCaps = HardwareCapabilities.probeCamera(openCameraId, chars)
        val fpsRanges = chars.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES).orEmpty()
        val fixedFpsSupported = fpsRanges.any { it.upper == videoFps && it.lower == videoFps }
        val stdFpsSupported = fixedFpsSupported ||
            (videoFps >= HIGH_VIDEO_FPS && sensorCaps.max60FpsWidth >= 1280 && fpsRanges.any { it.upper >= videoFps })
        val rawProfileMaxW = if (videoFps >= HIGH_VIDEO_FPS) effectiveHighFpsMaxWidth() else VIDEO_MAX_WIDTH
        val profileMaxW = maxVideoWidthOverride?.let { minOf(it, rawProfileMaxW) } ?: rawProfileMaxW
        // MediaTek Camera2 only lists 1080p at 16.67ms in StreamConfigurationMap; 2K (2560x1440)
        // and 4K at 60fps (and dual physical UW+Main 1080p60) are unlocked via hfpsMode=1.
        val needHfpsForHighRes = video && !vendorSession && videoFps >= HIGH_VIDEO_FPS &&
            (profileMaxW > VIDEO_MAX_WIDTH || maxVideoWidthOverride != null) &&
            hfpsMaxWidth(chars, requireEis = videoStabilizationEnabled) >= profileMaxW
        val hfpsKey = if (video && !vendorSession && videoFps >= HIGH_VIDEO_FPS && (!fixedFpsSupported || needHfpsForHighRes) && !hfpsRefused) {
            hfps60Key(chars)
        } else {
            null
        }
        hfps60Requested = hfpsKey != null
        val fps = when {
            stdFpsSupported -> videoFps
            hfps60Requested -> HIGH_VIDEO_FPS
            else -> DEFAULT_VIDEO_FPS
        }
        videoFpsRange = if (hfps60Requested) {
            Range(HIGH_VIDEO_FPS, HIGH_VIDEO_FPS)
        } else {
            fpsRanges.filter { it.upper >= fps }
                .minWithOrNull(compareBy<Range<Int>> { it.upper }.thenByDescending { it.lower })
        }
        videoFrameNs = 1_000_000_000L / fps
        if (hfpsKey != null) {
            vendorKeys = vendorKeys + hfpsKey
        }
        // Optimal 1080p for 30p dual-lens, and up to 2K QHD (2560x1440) @ 60fps HDR on flagship;
        // photos continue using full sensor resolution (jpegSize / rawSize untouched).
        // MediaTek HFPS 60fps (or HALs reporting 60fps via CamcorderProfile/YUV only) query sizes
        // cleanly up to maxW without rejecting 1080p60 when MediaRecorder minDuration is 33.3ms.
        val videoSize = if (vendorSession) VENDOR_VIDEO_SIZE else {
            val relaxDurationQuery = hfps60Requested || (!fixedFpsSupported && fps >= HIGH_VIDEO_FPS)
            val sizeQueryNs = if (relaxDurationQuery) 1_000_000_000L / DEFAULT_VIDEO_FPS else videoFrameNs
            val effectiveProfileMaxW = maxVideoWidthOverride?.let {
                minOf(it, if (fps >= HIGH_VIDEO_FPS) effectiveHighFpsMaxWidth() else VIDEO_MAX_WIDTH)
            } ?: if (fps >= HIGH_VIDEO_FPS) effectiveHighFpsMaxWidth() else VIDEO_MAX_WIDTH
            val maxW = if (hfps60Requested) {
                minOf(hfpsMaxWidth(chars, requireEis = videoStabilizationEnabled), effectiveProfileMaxW)
            } else {
                minOf(if (fps >= HIGH_VIDEO_FPS && sensorCaps.max60FpsWidth >= 1280) sensorCaps.max60FpsWidth else effectiveProfileMaxW, effectiveProfileMaxW)
            }
            CameraSizeUtils.chooseVideoSize(map, sizeQueryNs, maxW)
        }
        val videoPreviewSize = if (vendorSession) VENDOR_VIDEO_SIZE else CameraSizeUtils.choosePreviewSize(map, videoSize)

        val logicalOis = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)
            ?.contains(CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON) == true
        val physicalOis = if (!logicalOis && Build.VERSION.SDK_INT >= Build.VERSION_CODES.P && streamPhysicalId == null) {
            chars.physicalCameraIds.any { pid ->
                runCatching {
                    cameraManager.getCameraCharacteristics(pid)
                        .get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)
                        ?.contains(CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON) == true
                }.getOrDefault(false)
            }
        } else {
            false
        }
        oisSupported = logicalOis || physicalOis
        val abModes = chars.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_ANTIBANDING_MODES) ?: IntArray(0)
        antibandingMode = when {
            CameraMetadata.CONTROL_AE_ANTIBANDING_MODE_AUTO in abModes -> CameraMetadata.CONTROL_AE_ANTIBANDING_MODE_AUTO
            CameraMetadata.CONTROL_AE_ANTIBANDING_MODE_50HZ in abModes -> CameraMetadata.CONTROL_AE_ANTIBANDING_MODE_50HZ
            CameraMetadata.CONTROL_AE_ANTIBANDING_MODE_60HZ in abModes -> CameraMetadata.CONTROL_AE_ANTIBANDING_MODE_60HZ
            else -> null
        }
        val eisModes = chars.get(CameraCharacteristics.CONTROL_AVAILABLE_VIDEO_STABILIZATION_MODES) ?: IntArray(0)
        val hwEisBlocked = disableHwEis || isNoHwEisCamera(openCameraId)
        // Single-lens 1x Horizon Lock uses PREVIEW_STABILIZATION; HDR 60p uses disableHwEis=true
        // to bypass MediaTek's ~300 ms lookahead EIS buffer and run real-time OIS + 60fps Gyro EIS.
        val usePreviewEis = video && !vendorSession && (fps == HIGH_VIDEO_FPS || preferPreviewEis)
        eisMode = when {
            !videoStabilizationEnabled || vendorSession || hwEisBlocked -> null
            usePreviewEis && Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
                CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_PREVIEW_STABILIZATION in eisModes ->
                CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_PREVIEW_STABILIZATION
            CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_ON in eisModes -> CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_ON
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
                CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_PREVIEW_STABILIZATION in eisModes ->
                CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_PREVIEW_STABILIZATION
            else -> null
        }

        val hlg10Ready = Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            hardwareSystem.hevcMain10Supported &&
            sensorCaps.supportsTenBitHlg &&
            !hlg10Refused

        info = Info(
            selected, hardwareLevelName(chars), jpegSize, previewSize, rawSize, rawCapable, videoSize, videoPreviewSize,
            fps, zoomRange, Stabilization(oisSupported, eisMode != null || vendorEis.isNotEmpty()),
            vendorSession, hlg10Ready, sensorCaps,
        )
        Log.d(
            TAG,
            "Select ${selected.key}: camera $openCameraId${if (vendorSession) " (vendor video)" else ""}, " +
                "video=${videoSize}@${fps}fps (hfps=$hfps60Requested, hlg10=$hlg10Ready, 3dnr=${mtk3dnrKey != null}, " +
                "ois=$oisSupported, eis=$eisMode, max60EisW=${sensorCaps.max60FpsEisWidth}), vendor keys ${vendorKeys.map { it.name }}",
        )
        return info
    }

    /** MediaTek's own EIS switches, the vendor camera's working substitute for the standard key. */
    private fun vendorEisKeys(chars: CameraCharacteristics): List<VendorKey> =
        listOfNotNull(intKey(chars, VENDOR_EIS_MODE, 1), intKey(chars, VENDOR_PREVIEW_EIS, 1)).takeIf { it.size == 2 }.orEmpty()

    /** MediaTek HFPS 60fps vendor session key (unlocks 60fps & 2K/4K60 with Hardware EIS). */
    private fun hfps60Key(chars: CameraCharacteristics): VendorKey? {
        val modes = charIntArray(chars, VENDOR_AVAILABLE_HFPS_MODES) ?: return null
        if (1 !in modes) return null
        if (hfpsMaxWidth(chars, requireEis = false) < 1280) return null
        return intKey(chars, VENDOR_HFPS_MODE, 1)
    }

    /** Parses MediaTek (width, height, fps) triples to find the highest supported 60fps width. */
    private fun hfpsMaxWidth(chars: CameraCharacteristics, requireEis: Boolean): Int {
        val table = (if (requireEis) charIntArray(chars, VENDOR_AVAILABLE_HFPS_EIS_MAX_RES) else null)
            ?: charIntArray(chars, VENDOR_AVAILABLE_HFPS_MAX_RES)
            ?: return VIDEO_MAX_WIDTH
        var bestW = 0
        var i = 0
        while (i + 2 < table.size) {
            val w = table[i]
            val fps = table[i + 2]
            if (fps >= HIGH_VIDEO_FPS && w > bestW) bestW = w
            i += 3
        }
        return if (bestW >= 1280) bestW else VIDEO_MAX_WIDTH
    }

    /**
     * MediaTek hardware Video HDR (staggered/DCG VHDR) + NPU Video AINR session/request keys,
     * enabled only when the camera characteristics advertise the corresponding mode values.
     */
    private fun videoHdrAinrKeys(chars: CameraCharacteristics): List<VendorKey> {
        val keys = mutableListOf<VendorKey>()
        val hdrVideoModes = charIntArray(chars, VENDOR_AVAILABLE_HDR_VIDEO_MODES)
        if (hdrVideoModes != null && VENDOR_HDR_VIDEO_ON in hdrVideoModes) {
            intKey(chars, VENDOR_SESSION_HDR_MODE, VENDOR_HDR_VIDEO_ON)?.let(keys::add)
            intKey(chars, VENDOR_HDR_MODE, VENDOR_HDR_VIDEO_ON)?.let(keys::add)
        }
        val ainrModes = charIntArray(chars, VENDOR_AVAILABLE_VIDEO_AINR_MODES)
        if (ainrModes != null && 1 in ainrModes) {
            intKey(chars, VENDOR_VIDEO_AINR_MODES, 1)?.let(keys::add)
        }
        return keys
    }

    @Suppress("UNCHECKED_CAST")
    private fun charIntArray(chars: CameraCharacteristics, name: String): IntArray? {
        val key = chars.keys.firstOrNull { it.name == name } as? CameraCharacteristics.Key<IntArray> ?: return null
        return runCatching { chars.get(key) }.getOrNull()
    }

    @Suppress("UNCHECKED_CAST")
    private fun findResultIntKey(chars: CameraCharacteristics, name: String): CaptureResult.Key<IntArray>? =
        chars.availableCaptureResultKeys.firstOrNull { it.name == name } as? CaptureResult.Key<IntArray>

    private fun findKey(chars: CameraCharacteristics, name: String): CaptureRequest.Key<*>? {
        val sessionKeys = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) chars.availableSessionKeys else emptyList()
        return (sessionKeys + chars.availableCaptureRequestKeys).firstOrNull { it.name == name }
    }

    // Vendor tags have no public type; MediaTek's are int32 arrays, Xiaomi photo toggles are byte arrays.
    @Suppress("UNCHECKED_CAST")
    private fun intKey(chars: CameraCharacteristics, name: String, value: Int): VendorKey? =
        (findKey(chars, name) as CaptureRequest.Key<IntArray>?)?.let { key ->
            VendorKey(name) { b -> runCatching { b.set(key, intArrayOf(value)) } }
        }

    @Suppress("UNCHECKED_CAST")
    private fun byteKey(chars: CameraCharacteristics, name: String, value: Byte): VendorKey? =
        (findKey(chars, name) as CaptureRequest.Key<ByteArray>?)?.let { key ->
            VendorKey(name) { b -> runCatching { b.set(key, byteArrayOf(value)) } }
        }

    /**
     * Every value the HAL treats as a session key, for video. They go into the session parameters
     * AND every request, identically: a request whose session key differs from the session makes
     * the HAL reconfigure, and on the vendor camera Xiaomi reconfigures as op mode 0x9200, which
     * aborts camerahalserver.
     */
    private fun applySessionKeys(builder: CaptureRequest.Builder) {
        if (mode != Mode.VIDEO) return
        videoFpsRange?.let { builder.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it) }
        val hwEisActive = (!vendorSession && !dualSession && eisMode != null) ||
            (vendorSession && videoStabilizationEnabled)
        // Xiaomi stock camera & Android Camera2 mutual-exclusion rule:
        //  - When Hardware EIS (PREVIEW_STABILIZATION / ON) is active, set OIS=OFF so MediaTek's
        //    ISP fuses its 1000 Hz OIS Hall sensor + EIS warp cleanly without OIS fighting EIS.
        //  - When Software 3D Quaternion Gyro EIS is active (dual streams), set OIS=OFF so the
        //    lens stays locked to the chassis and the 400 Hz gyro matches pixel motion 1:1.
        //  - Only enable standalone OIS=ON when both Hardware EIS and Software EIS are OFF.
        val enableOis = oisSupported && !hwEisActive && !softwareGyroEisActive
        builder.set(
            CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE,
            if (enableOis) CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_ON else CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_OFF,
        )
        if (!vendorSession) {
            val eis = if (dualSession) null else eisMode
            builder.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, eis ?: CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF)
        }
        vendorKeys.forEach { it.apply(builder) }
    }

    /** Toggles standalone OIS live (OFF while software 3D Quaternion EIS runs, ON when EIS is off). */
    fun updateSoftwareGyroEis(active: Boolean, resubmit: Boolean = true) {
        if (softwareGyroEisActive == active) return
        softwareGyroEisActive = active
        if (resubmit && mode == Mode.VIDEO) schedulePreviewRequest()
    }

    /** Zoom ratio that frames like [lens]: UW = the widest ratio, front/main = 1x, tele = its factor. */
    fun presetZoom(lens: Lens, range: Range<Float>): Float = when {
        lens.front -> 1f
        lens.zoomFactor < 1f -> range.lower
        else -> lens.zoomFactor.coerceIn(range.lower, range.upper)
    }

    /** Current zoom ratio, or null in lens mode. */
    val zoom: Float?
        get() = zoomRatio

    /**
     * Changes zoom in place (no session rebuild). Posts onto [cameraHandler] coalesced at camera
     * frame cadence so 120/144 Hz UI gestures/animations never block on synchronous Binder IPC.
     */
    fun setZoom(ratio: Float) {
        val range = info.zoomRange ?: return
        zoomRatio = ratio.coerceIn(range.lower, range.upper)
        // A dual session's zoom is drawn by the GPU; the camera stays at 1x.
        if (!dualSession) {
            schedulePreviewRequest()
        }
    }

    // (physical id, callback) waiting for the HAL to report that camera as active.
    private val activeWaiter = AtomicReference<Pair<String, Runnable>?>(null)

    /**
     * Factory-calibrated dimensionless horizontal pinhole focal ratio `f_x / sensorWidth` for a
     * physical camera, preferring laser-calibrated `LENS_INTRINSIC_CALIBRATION` (like iPhone's
     * `AVCaptureCameraCalibrationData.intrinsicMatrix`) with physical `focalMm / sensorWidthMm` fallback.
     */
    private fun normalizedSensorFocalWidth(chars: CameraCharacteristics): Float? {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val intr = chars.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION)
            val preW = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
                chars.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE)?.width() ?: 0
            } else {
                0
            }
            val actW = chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)?.width() ?: 0
            if (intr != null && intr.size >= 3 && intr[0] > 100f && (preW > 100 || actW > 100)) {
                val cx = intr[2]
                val refW = when {
                    preW > 100 && actW > 100 && cx > 50f ->
                        if (kotlin.math.abs(cx - preW * 0.5f) <= kotlin.math.abs(cx - actW * 0.5f)) preW else actW
                    preW > 100 -> preW
                    else -> actW
                }
                val ratio = intr[0] / refW.toFloat()
                if (ratio in 0.18f..12.0f) return ratio
            }
        }
        val focalMm = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull()
        val physW = chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)?.width
        if (focalMm != null && physW != null && focalMm > 0.5f && physW > 0.5f) {
            val ratio = focalMm / physW
            if (ratio in 0.18f..12.0f) return ratio
        }
        return null
    }

    /**
     * Exact factory optical scale correction (`trueFocalRatio / nominalStopRatio`) between two
     * physical sensors (e.g. Xiaomi 15T Pro UW `0.42545` / Main `0.65777` = `0.6468x` vs nominal
     * `0.60x` -> `1.0780f`), eliminating magnification jumps across dual-stream lens switches.
     */
    fun pairOpticalScalePrior(
        widePhysicalId: String,
        telePhysicalId: String,
        wideNominalStop: Float,
        teleNominalStop: Float,
    ): Float = runCatching {
        val fWide = normalizedSensorFocalWidth(cameraManager.getCameraCharacteristics(widePhysicalId)) ?: return 1f
        val fTele = normalizedSensorFocalWidth(cameraManager.getCameraCharacteristics(telePhysicalId)) ?: return 1f
        val trueRatio = fWide / fTele
        val nominalRatio = (wideNominalStop / teleNominalStop.coerceAtLeast(0.01f)).coerceAtLeast(0.01f)
        val prior = (trueRatio / nominalRatio).coerceIn(0.85f, 1.25f)
        Log.d(
            TAG,
            String.format(
                java.util.Locale.US,
                "Optical calibration [%s->%s]: fWide=%.5f fTele=%.5f trueRatio=%.4f nominal=%.4f scalePrior=%.4f",
                widePhysicalId,
                telePhysicalId,
                fWide,
                fTele,
                trueRatio,
                nominalRatio,
                prior,
            ),
        )
        prior
    }.getOrDefault(1f)

    /** Physical 3D baseline distance (meters) between two rear sensors from `LENS_POSE_TRANSLATION`. */
    fun pairBaselineMeters(widePhysicalId: String, telePhysicalId: String): Float = runCatching {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.P) return 0.025f
        val wPose = cameraManager.getCameraCharacteristics(widePhysicalId)
            .get(CameraCharacteristics.LENS_POSE_TRANSLATION)
        val tPose = cameraManager.getCameraCharacteristics(telePhysicalId)
            .get(CameraCharacteristics.LENS_POSE_TRANSLATION)
        if (wPose != null && tPose != null && wPose.size >= 2 && tPose.size >= 2) {
            val b = kotlin.math.hypot(wPose[0] - tPose[0], wPose[1] - tPose[1])
            if (b in 0.004f..0.075f) return b
        }
        0.025f
    }.getOrDefault(0.025f)

    /**
     * Zooming out onto a wider lens: this HAL only brings it up once asked for a view the current
     * lens can't give, then sends no frames while it starts. Mid-animation that reads as a stall
     * and a jump (measured +47% in one frame from 1x). So go to [zoom], just past the switch,
     * wait for [physicalId] to become active (or [timeoutMs]), then run [ready] on the main
     * thread; the zoom animation starts from there.
     */
    fun prepareLens(physicalId: String, zoom: Float, timeoutMs: Long, ready: () -> Unit) {
        val range = info.zoomRange
        if (range == null || lastActivePhysicalId == physicalId) return ready()
        val callback = Runnable(ready)
        activeWaiter.getAndSet(physicalId to callback)
        setZoom(zoom)
        mainHandler.postDelayed({
            val waiter = activeWaiter.get()
            if (waiter?.second === callback && activeWaiter.compareAndSet(waiter, null)) {
                Log.d(TAG, "Camera $physicalId not active after $timeoutMs ms, zooming anyway")
                callback.run()
            }
        }, timeoutMs)
    }

    /**
     * The part of [result] describing the lens in use. For a physical lens behind the logical
     * camera, the logical result may describe a different sensor, so its own result is used.
     */
    private fun lensResult(result: TotalCaptureResult): CaptureResult {
        val physicalId = streamPhysicalId ?: return result
        val physical = when {
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.S -> result.physicalCameraTotalResults[physicalId]
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.P -> {
                @Suppress("DEPRECATION")
                result.physicalCameraResults[physicalId]
            }
            else -> null
        }
        if (!physicalResultLogged) {
            physicalResultLogged = true
            Log.d(
                TAG,
                "Lens ${lens.key}: physical result ${if (physical != null) "present" else "MISSING, using logical"}" +
                    " (focal ${(physical ?: result).get(CaptureResult.LENS_FOCAL_LENGTH)} mm)",
            )
        }
        return physical ?: result
    }

    /** Rotation the sensor image needs to appear upright for the given device orientation. */
    fun captureOrientation(deviceOrientation: Int): Int = jpegOrientation(deviceOrientation)

    @SuppressLint("MissingPermission")
    suspend fun open(): CameraDevice = withContext(Dispatchers.IO) {
        suspendCancellableCoroutine { cont ->
            cameraManager.openCamera(openCameraId, object : CameraDevice.StateCallback() {
                override fun onOpened(camera: CameraDevice) {
                    if (cont.isActive) {
                        device = camera
                        cont.resume(camera)
                    } else {
                        camera.close()
                    }
                }

                override fun onDisconnected(camera: CameraDevice) = lost(camera, "Kamera terputus")

                override fun onError(camera: CameraDevice, error: Int) = lost(camera, "Camera error code $error")

                private fun lost(camera: CameraDevice, reason: String) {
                    camera.close()
                    val wasOpen = device === camera
                    if (wasOpen) {
                        device = null
                        session = null
                    }
                    if (cont.isActive) {
                        cont.resumeWithException(IllegalStateException(reason))
                    } else if (wasOpen) {
                        // After a successful open: e.g. the camera HAL process crashed and restarted.
                        Log.w(TAG, "Camera lost while running: $reason")
                        mainHandler.post { deviceLostListener?.invoke(reason) }
                    }
                }
            }, cameraHandler)
        }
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
     * When [useHlg10] is true (API 33+), configures native 10-bit BT.2020 HLG (`DynamicRangeProfiles.HLG10`)
     * straight from the sensor ISP to both preview and HEVC Main10 encoder.
     */
    suspend fun startVideoSession(surface: Surface, encoderSurface: Surface, useHlg10: Boolean = false) {
        val camera = device ?: error("Kamera belum dibuka")
        previewSurface = surface
        recorderSurface = encoderSurface
        mode = Mode.VIDEO
        dualSession = false
        hlg10Active = useHlg10 && Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU

        val drProfile = if (hlg10Active && Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            DynamicRangeProfiles.HLG10
        } else {
            1L
        }
        session = createSession(camera, listOf(surface, encoderSurface), dynamicRangeProfile = drProfile)
        submitPreviewRequest()
    }

    /**
     * Video session for the GPU pipeline: the camera only feeds [input]; the pipeline draws the
     * preview and, while recording, the encoder. Its buffers carry monotonic timestamps, the
     * clock the recorder's audio uses.
     */
    /**
     * Video session with two lenses streaming at once, straight from their physical cameras
     * ([streams]: surface and physical camera id), for the GPU to zoom across (DualZoomPipeline).
     * The HAL doesn't switch lenses or zoom then; EIS is off (it doesn't apply to physical streams).
     */
    suspend fun startDualVideoSession(streams: List<Pair<Surface, String>>) {
        val camera = device ?: error("Kamera belum dibuka")
        previewSurface = streams.first().first
        extraTargets = streams.drop(1).map { it.first }
        recorderSurface = null
        mode = Mode.VIDEO
        dualSession = true
        stabResultLogged = false

        session = createSession(
            camera,
            streams.map { it.first },
            monotonicTimestamp = true,
            physicalIds = streams.map { it.second },
        )
        submitPreviewRequest()
    }

    /**
     * Moves a dual session to another pair of lenses. This HAL only takes the new pair after the
     * device is closed and has rested (~0.3 s, probed); straight away it aborts.
     *
     * Runs the blocking close/open/configure IPC calls on Dispatchers.IO so the UI thread and
     * zoom ValueAnimator never stall.
     */
    suspend fun switchDualPair(streams: List<Pair<Surface, String>>) {
        withContext(Dispatchers.IO) {
            val oldSession = session
            session = null
            val oldDevice = device
            device = null
            oldSession?.close()
            oldDevice?.close()
        }
        delay(DUAL_PAIR_SWITCH_PAUSE_MS)
        open()
        startDualVideoSession(streams)
    }

    suspend fun startPipelineVideoSession(input: Surface, useHlg10: Boolean = false) {
        val camera = device ?: error("Kamera belum dibuka")
        previewSurface = input
        extraTargets = emptyList()
        recorderSurface = null
        mode = Mode.VIDEO
        dualSession = false
        val profile = if (useHlg10 && Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            DynamicRangeProfiles.HLG10
        } else {
            DynamicRangeProfiles.STANDARD
        }
        hlg10Active = profile == DynamicRangeProfiles.HLG10

        session = createSession(camera, listOf(input), monotonicTimestamp = true, dynamicRangeProfile = profile)
        submitPreviewRequest()
    }

    fun setFlashMode(newMode: FlashMode) {
        if (flashMode == newMode) return
        flashMode = newMode
        if (mode == Mode.PHOTO) submitPreviewRequest()
    }

    fun setVideoTorch(enabled: Boolean) {
        if (videoTorchEnabled == enabled) return
        videoTorchEnabled = enabled
        if (mode == Mode.VIDEO) submitPreviewRequest()
    }

    fun setRecording(enabled: Boolean) {
        recording = enabled
        Log.d(TAG, "Recording ${if (enabled) "start" else "stop"} on ${lens.key}, video ${info.videoSize}, preview ${info.videoPreviewSize}")
        submitPreviewRequest()
    }

    /** Applies new manual settings to the live preview without rebuilding the session. */
    fun applySettings(newSettings: ManualSettings) {
        settings = newSettings
        schedulePreviewRequest()
    }

    /**
     * Dynamically adjusts highlight-protection AE offset (in EV stops, <= 0) during video HDR.
     * Coalesced onto [cameraHandler] so background GL/metering threads NEVER block or race on Binder IPC.
     */
    fun setHdrAutoEvStops(evStops: Float) {
        val evRange = capabilities.evRange ?: return
        val step = capabilities.evStep
        if (step <= 0f) return
        val wantedSteps = if (mode == Mode.VIDEO && videoHdrEnabled && settings.exposureAuto) {
            (evStops / step).roundToInt().coerceIn(evRange.lower, 0)
        } else {
            0
        }
        if (wantedSteps == hdrAutoEvSteps) return
        hdrAutoEvSteps = wantedSteps
        schedulePreviewRequest()
    }

    private fun schedulePreviewRequest() {
        if (Thread.currentThread() === cameraThread) {
            previewSubmitPending.set(false)
            submitPreviewRequest()
        } else if (previewSubmitPending.compareAndSet(false, true)) {
            cameraHandler.post(coalescedPreviewSubmit)
        }
    }

    private fun submitPreviewRequest() {
        if (device == null) return
        val captureSession = session ?: return
        val surface = previewSurface ?: return
        try {
            val template = if (mode == Mode.VIDEO) CameraDevice.TEMPLATE_RECORD else CameraDevice.TEMPLATE_PREVIEW
            val request = buildRequest(captureSession.device, template, surface, repeating = true)
            extraTargets.forEach(request::addTarget)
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
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                (if (dualSession) 1f else zoomRatio)?.let { set(CaptureRequest.CONTROL_ZOOM_RATIO, it) }
            }
            if (oisSupported && mode != Mode.VIDEO) {
                set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_ON)
            }
            val skipFdForLite60 = mode == Mode.VIDEO && videoFrameNs <= 20_000_000L && DeviceProfile.current.lightweightGpuOnly
            if (faceDetectMode != CameraMetadata.STATISTICS_FACE_DETECT_MODE_OFF && !skipFdForLite60) {
                set(CaptureRequest.STATISTICS_FACE_DETECT_MODE, faceDetectMode)
            }
            applySessionKeys(this)
            applyExposure(this, repeating = repeating)
            applyFocus(this)
            applyWhiteBalance(this)
            // HIGH_QUALITY may slow the frame rate, so photo preview shows FAST instead;
            // stills and video get exactly what the user chose.
            applyProcessing(this, previewOnly = repeating && mode == Mode.PHOTO)
        }

    private fun applyExposure(builder: CaptureRequest.Builder, repeating: Boolean) {
        val s = settings
        val video = mode == Mode.VIDEO
        if (s.exposureAuto || !capabilities.manualExposure) {
            val aeMode = when {
                !flashAvailable || video -> CaptureRequest.CONTROL_AE_MODE_ON
                flashMode == FlashMode.ON -> CaptureRequest.CONTROL_AE_MODE_ON_ALWAYS_FLASH
                flashMode == FlashMode.AUTO -> CaptureRequest.CONTROL_AE_MODE_ON_AUTO_FLASH
                else -> CaptureRequest.CONTROL_AE_MODE_ON
            }
            builder.set(CaptureRequest.CONTROL_AE_MODE, aeMode)
            antibandingMode?.let { builder.set(CaptureRequest.CONTROL_AE_ANTIBANDING_MODE, it) }
            if (flashAvailable) {
                val hwFlash = when {
                    video && videoTorchEnabled -> CaptureRequest.FLASH_MODE_TORCH
                    !video && !repeating && flashMode == FlashMode.ON -> CaptureRequest.FLASH_MODE_SINGLE
                    else -> CaptureRequest.FLASH_MODE_OFF
                }
                builder.set(CaptureRequest.FLASH_MODE, hwFlash)
            }
            val ev = capabilities.evRange
            val extra = if (video && videoHdrEnabled) hdrAutoEvSteps else 0
            if (ev != null) {
                builder.set(
                    CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION,
                    (s.evSteps + extra).coerceIn(ev.lower, ev.upper),
                )
            }
            return
        }
        builder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
        if (flashAvailable) {
            val hwFlash = when {
                video && videoTorchEnabled -> CaptureRequest.FLASH_MODE_TORCH
                !video && !repeating && flashMode == FlashMode.ON -> CaptureRequest.FLASH_MODE_SINGLE
                else -> CaptureRequest.FLASH_MODE_OFF
            }
            builder.set(CaptureRequest.FLASH_MODE, hwFlash)
        }
        builder.set(CaptureRequest.SENSOR_SENSITIVITY, s.iso)
        if (video) {
            // Fixed frame duration keeps the encoder at a steady frame rate.
            builder.set(CaptureRequest.SENSOR_EXPOSURE_TIME, minOf(s.exposureNs, videoFrameNs))
            builder.set(CaptureRequest.SENSOR_FRAME_DURATION, videoFrameNs)
        } else {
            builder.set(CaptureRequest.SENSOR_EXPOSURE_TIME, s.exposureNs)
            // Frame duration must cover the exposure; otherwise aim for ~30 fps preview.
            builder.set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(s.exposureNs, PREVIEW_FRAME_NS))
        }
    }

    private fun applyProcessing(builder: CaptureRequest.Builder, previewOnly: Boolean) {
        val s = settings
        val nrModes = capabilities.noiseReductionModes
        val nr = if (s.noiseReductionMode == ManualSettings.NR_AUTO) autoNoiseReduction(nrModes) else s.noiseReductionMode
        if (nr in nrModes) {
            val fast = CaptureRequest.NOISE_REDUCTION_MODE_FAST
            val useFast = previewOnly && nr == CaptureRequest.NOISE_REDUCTION_MODE_HIGH_QUALITY && fast in nrModes
            builder.set(CaptureRequest.NOISE_REDUCTION_MODE, if (useFast) fast else nr)
        }
        // Enable MediaTek hardware ISP 3D Temporal NR in video mode (zero GPU/CPU cost).
        if (mode == Mode.VIDEO && nr != CaptureRequest.NOISE_REDUCTION_MODE_OFF) {
            mtk3dnrKey?.apply(builder)
        }
        val edgeModes = capabilities.edgeModes
        if (s.edgeMode in edgeModes) {
            val fast = CaptureRequest.EDGE_MODE_FAST
            // In Video mode, avoid MediaTek's harsh HQ sharpening halos (which bake overly high
            // micro-contrast onto concrete & human skin); FAST stays clean while GPU RCAS handles crop.
            val useFast = (previewOnly || (mode == Mode.VIDEO && aiEnhanceEnabled)) &&
                s.edgeMode == CaptureRequest.EDGE_MODE_HIGH_QUALITY && fast in edgeModes
            builder.set(CaptureRequest.EDGE_MODE, if (useFast) fast else s.edgeMode)
        }
    }

    /**
     * NR strength from the metered ISO: in good light the ISP's high-quality NR smears hair and
     * fabric for no visible noise gain (measured on tele: half the fine detail of the main lens
     * at ISO 76), so it only ramps up as noise actually appears.
     */
    private fun autoNoiseReduction(available: IntArray, isoOverride: Int? = null): Int {
        val iso = isoOverride ?: lastIso ?: return CaptureRequest.NOISE_REDUCTION_MODE_FAST
        // In Video HDR mode, ETTR pulls exposure down and GPU Smart HDR lifts shadows +2..3.5 stops;
        // keeping ISP NR at least FAST (never OFF) eliminates shadow speckle before GPU TNR.
        if (mode == Mode.VIDEO && videoHdrEnabled) {
            val wanted = if (videoFrameNs <= 20_000_000L || iso < 600) {
                CaptureRequest.NOISE_REDUCTION_MODE_FAST
            } else {
                CaptureRequest.NOISE_REDUCTION_MODE_HIGH_QUALITY
            }
            return if (wanted in available) wanted else available.lastOrNull() ?: wanted
        }
        val wanted = when {
            iso < AUTO_NR_OFF_BELOW_ISO -> CaptureRequest.NOISE_REDUCTION_MODE_OFF
            iso < AUTO_NR_FAST_BELOW_ISO -> CaptureRequest.NOISE_REDUCTION_MODE_FAST
            else -> CaptureRequest.NOISE_REDUCTION_MODE_HIGH_QUALITY
        }
        return if (wanted in available) wanted else available.lastOrNull() ?: wanted
    }

    /**
     * Pro Tap-to-Focus & Tap-to-Meter at upright viewfinder normalized coordinates `(normX, normY)`
     * in `0..1`. Maps cleanly through sensor orientation, front-camera mirror, and active zoom crop,
     * triggers immediate AF lock, and returns gracefully to continuous AF/AE after 4 seconds.
     */
    fun tapToFocus(normX: Float, normY: Float) {
        if (!::characteristics.isInitialized || device == null || session == null) return
        if (!settings.focusAuto) return
        if (maxAfRegions <= 0 && maxAeRegions <= 0) return

        val x = normX.coerceIn(0.05f, 0.95f)
        val y = normY.coerceIn(0.05f, 0.95f)
        val isFront = characteristics.get(CameraCharacteristics.LENS_FACING) == CameraMetadata.LENS_FACING_FRONT
        val ux = if (isFront) 1f - x else x
        val uy = y

        // Map upright portrait coordinates -> sensor active-array normalized coordinates.
        val orient = (characteristics.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90) % 360
        val sx: Float
        val sy: Float
        when (orient) {
            90 -> {
                sx = uy
                sy = 1f - ux
            }
            270 -> {
                sx = 1f - uy
                sy = ux
            }
            180 -> {
                sx = 1f - ux
                sy = 1f - uy
            }
            else -> {
                sx = ux
                sy = uy
            }
        }

        // Narrow into the zoomed center crop when digital zoom > 1x is active.
        val z = (zoomRatio ?: 1f).coerceAtLeast(1f)
        val sensorU = (0.5f + (sx - 0.5f) / z).coerceIn(0.02f, 0.98f)
        val sensorV = (0.5f + (sy - 0.5f) / z).coerceIn(0.02f, 0.98f)

        val aw = activeArrayWidth.toInt().coerceAtLeast(1)
        val ah = activeArrayHeight.toInt().coerceAtLeast(1)
        val boxW = (aw * 0.14f / z).toInt().coerceIn(80, aw / 2)
        val boxH = (ah * 0.14f / z).toInt().coerceIn(80, ah / 2)
        val left = ((sensorU * aw).toInt() - boxW / 2).coerceIn(0, (aw - boxW).coerceAtLeast(0))
        val top = ((sensorV * ah).toInt() - boxH / 2).coerceIn(0, (ah - boxH).coerceAtLeast(0))
        val rect = MeteringRectangle(left, top, boxW, boxH, MeteringRectangle.METERING_WEIGHT_MAX - 1)

        cameraHandler.post {
            val captureSession = session ?: return@post
            val surface = previewSurface ?: return@post
            if (device == null) return@post
            tapMeteringRect = rect
            cameraHandler.removeCallbacks(clearTapFocus)
            try {
                val template = if (mode == Mode.VIDEO) CameraDevice.TEMPLATE_RECORD else CameraDevice.TEMPLATE_PREVIEW
                // 1) Update repeating request with the tapped AF/AE region.
                submitPreviewRequest()
                // 2) Fire a one-shot AF trigger so the lens locks onto the tapped point immediately.
                if (maxAfRegions > 0) {
                    val trigger = buildRequest(captureSession.device, template, surface, repeating = true)
                    extraTargets.forEach(trigger::addTarget)
                    if (mode == Mode.VIDEO && recording) recorderSurface?.let(trigger::addTarget)
                    trigger.set(CaptureRequest.CONTROL_AF_TRIGGER, CaptureRequest.CONTROL_AF_TRIGGER_START)
                    captureSession.capture(trigger.build(), null, cameraHandler)
                }
                // Return to full-frame continuous AF/AE after 4s so panning/walking stays in focus.
                cameraHandler.postDelayed(clearTapFocus, TAP_FOCUS_HOLD_MS)
            } catch (e: Exception) {
                Log.w(TAG, "Tap-to-focus gagal", e)
            }
        }
    }

    private fun applyFocus(builder: CaptureRequest.Builder) {
        val s = settings
        val tapRect = tapMeteringRect
        if (tapRect != null && s.exposureAuto && maxAeRegions > 0) {
            builder.set(CaptureRequest.CONTROL_AE_REGIONS, arrayOf(tapRect))
        }
        if (s.focusAuto || !capabilities.manualFocus) {
            val af = if (mode == Mode.VIDEO) {
                CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO
            } else {
                CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE
            }
            builder.set(CaptureRequest.CONTROL_AF_MODE, af)
            if (tapRect != null && maxAfRegions > 0) {
                builder.set(CaptureRequest.CONTROL_AF_REGIONS, arrayOf(tapRect))
            }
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
            total: TotalCaptureResult,
        ) {
            val result = lensResult(total)
            if (result.get(CaptureResult.CONTROL_AWB_MODE) == CaptureResult.CONTROL_AWB_MODE_AUTO) {
                result.get(CaptureResult.COLOR_CORRECTION_TRANSFORM)?.let { lastAutoTransform = it }
            }
            lastIso = result.get(CaptureResult.SENSOR_SENSITIVITY)
            lastExposureNs = result.get(CaptureResult.SENSOR_EXPOSURE_TIME)
            val logicalFocus = result.get(CaptureResult.LENS_FOCUS_DISTANCE)
            lastFocusDiopters = if (logicalFocus != null && logicalFocus > 0f) {
                logicalFocus
            } else if (dualSession && Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                mainPhysicalId?.let { pid ->
                    total.physicalCameraTotalResults[pid]?.get(CaptureResult.LENS_FOCUS_DISTANCE)
                } ?: logicalFocus
            } else {
                logicalFocus
            }
            val wbGains = result.get(CaptureResult.COLOR_CORRECTION_GAINS)
            val estKelvin = wbGains?.let { capabilities.whiteBalance?.estimateKelvin(it) }
            telemetry?.let { t ->
                lastIso?.let { t.iso = it }
                lastExposureNs?.let { t.exposureNs = it }
                lastFocusDiopters?.let { t.focusDiopters = it }
                estKelvin?.let { t.kelvin = it }
                if (wbGains != null) {
                    t.rGain = wbGains.red
                    t.gGain = (wbGains.greenEven + wbGains.greenOdd) * 0.5f
                    t.bGain = wbGains.blue
                }
                vhdrResultKey?.let { key ->
                    runCatching { total.get(key)?.firstOrNull() }.getOrNull()?.let { v ->
                        t.vhdrResult = v
                        if (v != lastLoggedVhdrResult) {
                            lastLoggedVhdrResult = v
                            Log.d(TAG, "Hardware VHDR result on camera $openCameraId (dual=$dualSession): $v")
                        }
                    }
                }
            }
            // Throttle face parcel unpacking to ~20 Hz (every 3rd frame) at 60fps and skip sorting
            // when Video HDR face relighting isn't listening — eliminates 40 JNI allocations/sec.
            if (faceDetectMode != CameraMetadata.STATISTICS_FACE_DETECT_MODE_OFF &&
                (videoFrameNs > 20_000_000L || total.frameNumber % 3L == 0L)
            ) {
                val faces = result.get(CaptureResult.STATISTICS_FACES)
                    ?.takeIf { it.isNotEmpty() }
                    ?: total.get(CaptureResult.STATISTICS_FACES)
                val count = faces?.size ?: 0
                telemetry?.faceCount = count
                val listener = faceListener
                if (listener != null && (mode != Mode.VIDEO || videoHdrEnabled)) {
                    var bestFace: android.hardware.camera2.params.Face? = null
                    var bestArea = -1L
                    if (faces != null) {
                        for (f in faces) {
                            val area = f.bounds.width().toLong() * f.bounds.height()
                            if (area > bestArea) {
                                bestArea = area
                                bestFace = f
                            }
                        }
                    }
                    if (bestFace != null) {
                        val b = bestFace.bounds
                        val cx = (b.exactCenterX() / activeArrayWidth).coerceIn(0f, 1f)
                        val cy = (b.exactCenterY() / activeArrayHeight).coerceIn(0f, 1f)
                        val rx = (b.width() * 0.5f / activeArrayWidth).coerceIn(0.03f, 0.5f)
                        val ry = (b.height() * 0.5f / activeArrayHeight).coerceIn(0.03f, 0.5f)
                        listener(true, cx, cy, rx, ry)
                    } else {
                        listener(false, 0.5f, 0.5f, 0.15f, 0.15f)
                    }
                }
            }
            if (!stabResultLogged && mode == Mode.VIDEO) {
                stabResultLogged = true
                val logOis = total.get(CaptureResult.LENS_OPTICAL_STABILIZATION_MODE)
                val logEis = total.get(CaptureResult.CONTROL_VIDEO_STABILIZATION_MODE)
                val physStab = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                    total.physicalCameraTotalResults.entries.joinToString { (pid, pr) ->
                        "$pid:ois=${pr.get(CaptureResult.LENS_OPTICAL_STABILIZATION_MODE)}/eis=${pr.get(CaptureResult.CONTROL_VIDEO_STABILIZATION_MODE)}"
                    }
                } else {
                    ""
                }
                Log.d(TAG, "HAL stab result (dual=$dualSession): logical ois=$logOis eis=$logEis, physical=[$physStab]")
            }
            if (zoomRatio != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val active = total.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID)
                if (active != lastActivePhysicalId) {
                    Log.d(TAG, "Lens ${lens.key} via zoom ${zoomRatio}x: HAL active physical camera $active")
                    lastActivePhysicalId = active
                }
                activeWaiter.get()?.let { waiter ->
                    if (waiter.first == active && activeWaiter.compareAndSet(waiter, null)) mainHandler.post(waiter.second)
                }
                frameInfoListener?.let { listener ->
                    val zoom = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) total.get(CaptureResult.CONTROL_ZOOM_RATIO) else null
                    total.get(CaptureResult.SENSOR_TIMESTAMP)?.let { listener(it, active, zoom) }
                }
            }

            val now = SystemClock.uptimeMillis()
            val liveInterval = if (mode == Mode.VIDEO) VIDEO_LIVE_UPDATE_INTERVAL_MS else LIVE_UPDATE_INTERVAL_MS
            if (now - lastLivePostMs < liveInterval) return
            lastLivePostMs = now

            val live = LiveValues(
                iso = lastIso,
                exposureNs = lastExposureNs,
                focusDiopters = lastFocusDiopters,
                kelvin = estKelvin,
                activePhysicalId = lastActivePhysicalId,
            )
            mainHandler.post { liveListener?.invoke(live) }
        }

        override fun onCaptureFailed(session: CameraCaptureSession, request: CaptureRequest, failure: CaptureFailure) {
            failedFrames++
            if (failedFrames <= 5 || failedFrames % 30 == 0) {
                val physicalId = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) failure.physicalCameraId else null
                Log.w(
                    TAG,
                    "Repeating frame ${failure.frameNumber} failed on ${lens.key}: reason ${failure.reason}, " +
                        "image captured ${failure.wasImageCaptured()}, physical $physicalId " +
                        "(total failed $failedFrames)",
                )
            }
        }

        override fun onCaptureBufferLost(session: CameraCaptureSession, request: CaptureRequest, target: Surface, frameNumber: Long) {
            val which = if (target === recorderSurface) "encoder" else "preview"
            Log.w(TAG, "Buffer lost for $which on ${lens.key}, frame $frameNumber")
        }
    }

    @SuppressLint("WrongConstant")
    private suspend fun createSession(
        camera: CameraDevice,
        targets: List<Surface>,
        monotonicTimestamp: Boolean = false,
        physicalIds: List<String?>? = null,
        dynamicRangeProfile: Long = 1L,
    ): CameraCaptureSession = withContext(Dispatchers.IO) {
        suspendCancellableCoroutine { cont ->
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
                    if (vendorSession) VENDOR_VIDEO_SESSION_TYPE else SessionConfiguration.SESSION_REGULAR,
                    targets.mapIndexed { i, surface ->
                        OutputConfiguration(surface).apply {
                            (physicalIds?.getOrNull(i) ?: streamPhysicalId)?.let(::setPhysicalCameraId)
                            if (monotonicTimestamp && Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                                setTimestampBase(OutputConfiguration.TIMESTAMP_BASE_MONOTONIC)
                            }
                            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
                                dynamicRangeProfile != DynamicRangeProfiles.STANDARD
                            ) {
                                setDynamicRangeProfile(dynamicRangeProfile)
                            }
                        }
                    },
                    cameraExecutor,
                    callback,
                )
                if (mode == Mode.VIDEO) {
                    // The HAL picks the sensor modes (60 fps on UW/tele too) from these at configure time.
                    // Dual physical streams always keep logical zoom at 1x (matching buildRequest).
                    config.sessionParameters = camera.createCaptureRequest(CameraDevice.TEMPLATE_RECORD).apply {
                        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                            (if (dualSession) 1f else zoomRatio)?.let { set(CaptureRequest.CONTROL_ZOOM_RATIO, it) }
                        }
                        applySessionKeys(this)
                    }.build()
                }
                camera.createCaptureSession(config)
            } else {
                @Suppress("DEPRECATION")
                camera.createCaptureSession(targets, callback, cameraHandler)
            }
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
        val resultDeferred = CompletableDeferred<CaptureResult>()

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
            if (aiEnhanceEnabled && raw == null) {
                photoIspKeys.forEach { it.apply(this) }
            }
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
                resultDeferred.complete(lensResult(result))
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
                set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(ns, PREVIEW_FRAME_NS))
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
                } else if (s.noiseReductionMode == ManualSettings.NR_AUTO) {
                    // Match each bracket frame's ISP NR to its own ISO (so +2 EV shadow frames get HQ NR).
                    val nr = autoNoiseReduction(capabilities.noiseReductionModes, isoOverride = iso)
                    if (nr in capabilities.noiseReductionModes) {
                        set(CaptureRequest.NOISE_REDUCTION_MODE, nr)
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
                val actual = lensResult(result)
                Log.d(
                    TAG,
                    "Bracket frame (${lens.key}): ISO ${actual.get(CaptureResult.SENSOR_SENSITIVITY)} " +
                        "exp ${actual.get(CaptureResult.SENSOR_EXPOSURE_TIME)} ns " +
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
        activeWaiter.set(null)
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
        extraTargets = emptyList()
        dualSession = false
        hlg10Active = false
        softwareGyroEisActive = false
        recording = false
        hdrAutoEvSteps = 0
        tapMeteringRect = null
        cameraHandler.removeCallbacks(clearTapFocus)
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
        const val DEFAULT_VIDEO_FPS = 30
        // How far past a lens's own zoom to go when preparing the next wider lens (see prepareLens).
        const val PREPARE_ZOOM_FACTOR = 0.98f
        const val DUAL_PAIR_SWITCH_PAUSE_MS = 300L
        const val VIDEO_MAX_WIDTH = 1920
        const val HIGH_VIDEO_FPS = 60
        private const val PREVIEW_FRAME_NS = 1_000_000_000L / 30
        private const val AUTO_NR_OFF_BELOW_ISO = 200
        private const val AUTO_NR_FAST_BELOW_ISO = 800
        private const val TAG = "zeMaster"
        private const val LIVE_UPDATE_INTERVAL_MS = 150L
        private const val VIDEO_LIVE_UPDATE_INTERVAL_MS = 320L
        private const val TAP_FOCUS_HOLD_MS = 4000L
        private const val MAX_BRACKET_NS = 125_000_000L

        // Hidden logical back camera (physical 2/3/4) the stock camera records video from. With
        // MI video session type 0x8004 the HAL runs every lens, UW and tele included, at 60 fps.

        private const val VENDOR_VIDEO_CAMERA_ID = "5"
        private const val VENDOR_VIDEO_SESSION_TYPE = 0x8004
        private val VENDOR_VIDEO_SIZE = Size(1920, 1080)
        private const val VENDOR_EIS_MODE = "com.mediatek.eisfeature.eismode"
        private const val VENDOR_PREVIEW_EIS = "com.mediatek.eisfeature.previeweis"
        private const val VENDOR_AVAILABLE_HFPS_MODES = "com.mediatek.streamingfeature.availableHfpsModes"
        private const val VENDOR_AVAILABLE_HFPS_MAX_RES = "com.mediatek.streamingfeature.availableHfpsMaxResolutions"
        private const val VENDOR_AVAILABLE_HFPS_EIS_MAX_RES = "com.mediatek.streamingfeature.availableHfpsEISMaxResolutions"
        private const val VENDOR_HFPS_MODE = "com.mediatek.streamingfeature.hfpsMode"
        private const val VENDOR_AVAILABLE_3DNR_MODES = "com.mediatek.nrfeature.available3dnrmodes"
        private const val VENDOR_3DNR_MODE = "com.mediatek.nrfeature.3dnrmode"
        private const val VENDOR_AVAILABLE_HDR_VIDEO_MODES = "com.mediatek.hdrfeature.availableHdrModesVideo"
        private const val VENDOR_SESSION_HDR_MODE = "com.mediatek.hdrfeature.SessionParamhdrMode"
        private const val VENDOR_HDR_MODE = "com.mediatek.hdrfeature.hdrMode"
        private const val VENDOR_VHDR_RESULT = "com.mediatek.hdrfeature.vhdrResult"
        private const val VENDOR_HDR_VIDEO_ON = 3
        private const val VENDOR_AVAILABLE_VIDEO_AINR_MODES = "com.mediatek.videoainrfeature.videoAinrAvailableModes"
        private const val VENDOR_VIDEO_AINR_MODES = "com.mediatek.videoainrfeature.videoAinrModes"
        private const val VENDOR_XIAOMI_DEPURPLE = "xiaomi.depurple.enabled"
        private const val VENDOR_XIAOMI_INSENSORZOOM_DISABLE = "xiaomi.insensorzoom.disable"
        private val IDENTITY_TRANSFORM = ColorSpaceTransform(
            intArrayOf(1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1)
        )
    }
}
