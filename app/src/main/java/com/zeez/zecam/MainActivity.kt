package com.zeez.zecam

import android.Manifest
import android.content.Intent
import android.content.pm.ActivityInfo
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Outline
import android.graphics.RenderEffect
import android.graphics.Shader
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureResult
import android.graphics.SurfaceTexture
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.SystemClock
import android.provider.MediaStore
import android.util.Log
import android.view.KeyEvent
import android.view.OrientationEventListener
import android.view.Surface
import android.view.SurfaceHolder
import android.view.TextureView
import android.view.View
import android.view.ViewOutlineProvider
import android.view.WindowManager
import android.widget.ImageView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.edit
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.updateLayoutParams
import androidx.core.view.updatePadding
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import com.zeez.zecam.ai.NpuPhotoEnhancer
import com.zeez.zecam.audio.AudioEnhancer
import com.zeez.zecam.audio.AudioTuning
import com.zeez.zecam.camera.CameraController
import com.zeez.zecam.camera.CameraController.Mode
import com.zeez.zecam.camera.DeviceProfile
import com.zeez.zecam.camera.ImageSaver
import com.zeez.zecam.camera.Lens
import com.zeez.zecam.camera.ManualSettings
import com.zeez.zecam.camera.VideoRecorder
import com.zeez.zecam.camera.VideoTelemetry
import com.zeez.zecam.filter.PhotoFilter
import com.zeez.zecam.filter.PhotoFilterLut
import com.zeez.zecam.filter.PhotoFilterProcessor
import com.zeez.zecam.filter.PhotoWatermark
import kotlin.math.roundToInt
import com.zeez.zecam.gl.DualZoomPipeline
import com.zeez.zecam.gl.FramePipeline
import com.zeez.zecam.gl.GyroStabilizer
import com.zeez.zecam.gl.LensBlendPipeline
import com.zeez.zecam.gl.PhotoFilterPipeline
import com.zeez.zecam.gl.ToneTuning
import com.zeez.zecam.databinding.ActivityMainBinding
import com.zeez.zecam.hdr.ExifCopier
import com.zeez.zecam.hdr.HdrMerger
import com.zeez.zecam.hdr.MultiFrameDenoise
import com.zeez.zecam.ui.AudioEnhancerPanel
import com.zeez.zecam.ui.GridOverlayView
import com.zeez.zecam.ui.ManualControlsPanel
import com.zeez.zecam.ui.PhotoFilterPanel
import com.zeez.zecam.ui.ToneTuningPanel
import com.zeez.zecam.ui.ZoomControl
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var camera: CameraController
    private lateinit var saver: ImageSaver
    private lateinit var orientationListener: OrientationEventListener
    private lateinit var controlsPanel: ManualControlsPanel
    private lateinit var filterPanel: PhotoFilterPanel
    private lateinit var tonePanel: ToneTuningPanel
    private lateinit var audioPanel: AudioEnhancerPanel
    private lateinit var zoomControl: ZoomControl
    private var toneTuning: ToneTuning = ToneTuning.DEFAULT
    private var audioTuning: AudioTuning = AudioTuning.DEFAULT
    private val audioEnhancer = AudioEnhancer()

    private val profile = DeviceProfile.current
    private var mode = Mode.PHOTO
    private var cameraStarted = false
    private var cameraJob: Job? = null
    private var captureJob: Job? = null
    private var timerJob: Job? = null
    private var previewSurface: Surface? = null
    private var hdrSurfaceWaiter: CompletableDeferred<Surface>? = null
    private var hdrSurfaceValid = false
    private var videoRecorder: VideoRecorder? = null
    private val telemetry = VideoTelemetry()
    private lateinit var gyroStabilizer: GyroStabilizer
    private var deviceOrientation = OrientationEventListener.ORIENTATION_UNKNOWN
    private var rawEnabled = true
    // 0 = 0.6-1x dual 30fps, 1 = 1-5x dual 30fps, 2 = 1x HDR 60fps (single-lens + HW EIS/VHDR)
    private var preferredDualPair = 0
    private var videoHdrEnabled = false
    private var horizonLockEnabled = false
    private var aiEnhanceEnabled = true
    private var baseVideoZoomRange: android.util.Range<Float>? = null
    private var awaitingFirstFrame = false
    private var previewBufferSize: android.util.Size? = null
    // GPU path of the current video session (any kind), and the single-camera one when that's it.
    private var framePipeline: FramePipeline? = null
    private var pipeline: LensBlendPipeline? = null
    private var photoFilterPipeline: PhotoFilterPipeline? = null
    private var photoFilter = PhotoFilter.NONE
    private var photoFilterStrength = 1f
    private var watermarkStyle = PhotoWatermark.Style.CLASSIC
    // The HAL refused the dual-lens session this run; retry once after a brief HAL rest first.
    private var dualRefused = false
    private var dualRetried = false
    private var dual2kRefused = false
    // Dual-lens video: each back lens's zoom and physical camera (widest first), the pair of
    // neighbours streaming (index of its wider lens), and what waits for a pair change.
    private var dualStops: List<Pair<Float, String>> = emptyList()
    private var dualPair = 0
    private var pairJob: Job? = null
    private val pairWaiters = mutableListOf<() -> Unit>()
    private class PendingPairSwitch(val targetPair: Int, val triggerZoom: Float, val zoomingIn: Boolean)
    private var pendingPairSwitch: PendingPairSwitch? = null
    // Zoom the camera was sent ahead to while a preset animation plays (see prepareZoom).
    private var leadTarget: Float? = null
    // Physical camera the lead's target zoom belongs to.
    private var leadLens: String? = null
    // Highest zoom the camera may be sent while zooming out from a prepared wider lens.
    private var zoomCeiling: Float? = null
    private var lastRecoveryMs = 0L
    private var pendingHdrMerges = 0
    private var hwCapsProbedWithPermission = false

    /** Multi-frame processing for photo mode; the toggle cycles through these in order. */
    private enum class Processing(val label: Int) {
        NONE(R.string.hdr),
        HDR_NATURAL(R.string.hdr),
        HDR_BRIGHT(R.string.hdr_bright),
        MULTI_FRAME_NR(R.string.mfnr),
    }

    private var processing = Processing.NONE
    private var gridMode = GridOverlayView.Mode.OFF
    private lateinit var currentLens: Lens
    private var lastBackLens: Lens? = null
    // Zoom to restore when the same camera is reopened in zoom mode (null = the lens preset).
    private var currentZoom: Float? = null
    private var lastMediaUri: Uri? = null
    private var lastMediaMime: String = "image/*"

    private val requiredPermissions: Array<String> =
        if (Build.VERSION.SDK_INT <= Build.VERSION_CODES.P) {
            arrayOf(Manifest.permission.CAMERA, Manifest.permission.WRITE_EXTERNAL_STORAGE)
        } else {
            arrayOf(Manifest.permission.CAMERA)
        }

    private val permissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) {
            if (hasPermissions()) {
                ensureHardwareCapabilitiesProbed()
                updateModeUi()
                startCameraIfReady()
            } else {
                Toast.makeText(this, R.string.permission_denied, Toast.LENGTH_LONG).show()
            }
        }

    // Audio is optional: without it, video is recorded silently.
    private val audioPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        camera = CameraController(this)
        camera.telemetry = telemetry
        gyroStabilizer = GyroStabilizer(this)
        saver = ImageSaver(applicationContext)
        Log.d(TAG, "Active device profile: ${profile.id} (${profile.displayName}), lenses=${camera.lenses.map { "${it.key}:${it.cameraId}/${it.physicalId}@${it.label}" }}")
        val prefs = getPreferences(MODE_PRIVATE)
        val savedNrMode = prefs.getInt(PREF_NR_MODE, ManualSettings.NR_AUTO)
        val savedEdgeMode = prefs.getInt(PREF_EDGE_MODE, CameraMetadata.EDGE_MODE_HIGH_QUALITY)
        controlsPanel = ManualControlsPanel(
            binding = binding,
            initialNrMode = savedNrMode,
            initialEdgeMode = savedEdgeMode,
            onProcessingSaved = { nrMode, edgeMode ->
                prefs.edit {
                    putInt(PREF_NR_MODE, nrMode)
                    putInt(PREF_EDGE_MODE, edgeMode)
                }
            },
        ) { camera.applySettings(it) }
        camera.deviceLostListener = ::onCameraLost
        camera.liveListener = { values ->
            controlsPanel.onLiveValues(values)
        }

        // Keep composition grid & Tap-to-Focus overlay aligned 1:1 with the viewfinder frame.
        val alignGrid = View.OnLayoutChangeListener { v, _, _, _, _, _, _, _, _ ->
            if (v.visibility == View.VISIBLE && v.width > 0 && v.height > 0 &&
                (binding.gridOverlay.layoutParams.width != v.width || binding.gridOverlay.layoutParams.height != v.height)
            ) {
                binding.gridOverlay.updateLayoutParams {
                    width = v.width
                    height = v.height
                }
                binding.focusRing.updateLayoutParams {
                    width = v.width
                    height = v.height
                }
            }
        }
        binding.viewFinder.addOnLayoutChangeListener(alignGrid)
        binding.hdrViewFinder.addOnLayoutChangeListener(alignGrid)
        binding.hdrViewFinder.setOnTouchListener { _, ev -> binding.viewFinder.dispatchTouchEvent(ev) }
        binding.hdrViewFinder.holder.addCallback(object : SurfaceHolder.Callback {
            override fun surfaceCreated(holder: SurfaceHolder) {
                hdrSurfaceValid = true
                hdrSurfaceWaiter?.complete(holder.surface)
                hdrSurfaceWaiter = null
            }

            override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
                hdrSurfaceValid = holder.surface.isValid
                if (hdrSurfaceValid) {
                    hdrSurfaceWaiter?.complete(holder.surface)
                    hdrSurfaceWaiter = null
                }
            }

            override fun surfaceDestroyed(holder: SurfaceHolder) {
                hdrSurfaceValid = false
                hdrSurfaceWaiter = null
            }
        })

        val basePadding = (24 * resources.displayMetrics.density).toInt()
        ViewCompat.setOnApplyWindowInsetsListener(binding.root) { _, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            binding.topBar.updatePadding(top = bars.top + basePadding / 4)
            binding.controls.updatePadding(bottom = bars.bottom + basePadding / 2)
            insets
        }

        orientationListener = object : OrientationEventListener(this) {
            override fun onOrientationChanged(orientation: Int) {
                deviceOrientation = orientation
            }
        }

        binding.viewFinder.surfaceTextureListener = object : TextureView.SurfaceTextureListener {
            override fun onSurfaceTextureAvailable(texture: SurfaceTexture, width: Int, height: Int) {
                startCameraIfReady()
            }

            // TextureView resets the buffer to its own size on layout; the camera must keep
            // getting the size it was configured for.
            override fun onSurfaceTextureSizeChanged(texture: SurfaceTexture, width: Int, height: Int) {
                previewBufferSize?.let { texture.setDefaultBufferSize(it.width, it.height) }
            }
            override fun onSurfaceTextureDestroyed(texture: SurfaceTexture) = true
            override fun onSurfaceTextureUpdated(texture: SurfaceTexture) {
                if (awaitingFirstFrame) {
                    awaitingFirstFrame = false
                    hideTransitionCover()
                }
            }
        }

        binding.shutterButton.setOnClickListener {
            when {
                mode == Mode.VIDEO -> toggleRecording()
                processing == Processing.HDR_NATURAL -> takeHdrPhoto(HdrMerger.Look.NATURAL)
                processing == Processing.HDR_BRIGHT -> takeHdrPhoto(HdrMerger.Look.BRIGHT)
                processing == Processing.MULTI_FRAME_NR -> takeMultiFrameNrPhoto()
                else -> takePhoto()
            }
        }
        binding.modePhotoTab.setOnClickListener { switchMode(Mode.PHOTO) }
        binding.modeVideoTab.setOnClickListener { switchMode(Mode.VIDEO) }
        binding.galleryButton.apply {
            outlineProvider = object : ViewOutlineProvider() {
                override fun getOutline(view: View, outline: Outline) {
                    outline.setOval(0, 0, view.width, view.height)
                }
            }
            clipToOutline = true
            setOnClickListener { openGallery() }
        }
        val hasFrontAndBack = camera.lenses.any { it.front } && camera.lenses.any { !it.front }
        binding.cameraSwitchButton.visibility = if (hasFrontAndBack) View.VISIBLE else View.INVISIBLE
        binding.cameraSwitchButton.setOnClickListener { toggleFrontBack() }

        rawEnabled = prefs.getBoolean(PREF_RAW, profile.defaultRawEnabled)
        processing = Processing.entries.getOrNull(prefs.getInt(PREF_PROCESSING, 0)) ?: Processing.NONE
        preferredDualPair = prefs.getInt(PREF_DUAL_PAIR, 0).coerceIn(0, VIDEO_MODE_MAIN_60)
        videoHdrEnabled = prefs.getBoolean(PREF_VIDEO_HDR, false)
        horizonLockEnabled = prefs.getBoolean(PREF_HLOCK, false)
        aiEnhanceEnabled = prefs.getBoolean(PREF_AI_ENHANCE, true)
        gridMode = GridOverlayView.Mode.entries.getOrNull(prefs.getInt(PREF_GRID, 0)) ?: GridOverlayView.Mode.OFF
        binding.gridOverlay.mode = gridMode
        photoFilter = PhotoFilter.fromPrefKey(prefs.getString(PREF_PHOTO_FILTER, null))
        photoFilterStrength = prefs.getFloat(PREF_PHOTO_FILTER_STRENGTH, 1f).coerceIn(0f, 1f)
        watermarkStyle = if (prefs.contains(PREF_WATERMARK_STYLE)) {
            PhotoWatermark.Style.fromPrefKey(prefs.getString(PREF_WATERMARK_STYLE, null))
        } else if (prefs.contains(PREF_WATERMARK) && !prefs.getBoolean(PREF_WATERMARK, true)) {
            PhotoWatermark.Style.NONE
        } else {
            PhotoWatermark.Style.CLASSIC
        }
        filterPanel = PhotoFilterPanel(
            binding = binding,
            initialFilter = photoFilter,
            initialStrength = photoFilterStrength,
            onPackSelected = { pack ->
                lifecycleScope.launch(Dispatchers.Default) { PhotoFilterLut.warmPack(pack) }
            },
        ) { filter, strength ->
            photoFilter = filter
            photoFilterStrength = strength
            prefs.edit {
                putString(PREF_PHOTO_FILTER, filter.prefKey)
                putFloat(PREF_PHOTO_FILTER_STRENGTH, strength)
            }
            photoFilterPipeline?.setFilter(filter, strength)
            updateModeUi()
        }
        toneTuning = ToneTuning.loadFrom(prefs)
        tonePanel = ToneTuningPanel(
            binding = binding,
            initial = toneTuning,
        ) { updated ->
            toneTuning = updated
            updated.saveTo(prefs)
            (framePipeline as? DualZoomPipeline)?.setToneTuning(updated)
            pipeline?.setToneTuning(updated)
            updateModeUi()
        }
        audioTuning = AudioTuning.loadFrom(prefs)
        audioEnhancer.setTuning(audioTuning)
        audioPanel = AudioEnhancerPanel(
            binding = binding,
            initial = audioTuning,
        ) { updated ->
            audioTuning = updated
            updated.saveTo(prefs)
            audioEnhancer.setTuning(updated)
            updateModeUi()
        }
        controlsPanel.onSliderOpened = {
            filterPanel.dismiss()
            tonePanel.dismiss()
            audioPanel.dismiss()
            updateModeUi()
        }
        camera.videoHdrEnabled = videoHdrEnabled
        camera.aiEnhanceEnabled = aiEnhanceEnabled
        camera.videoStabilizationEnabled = prefs.getBoolean(PREF_EIS, true)

        binding.rawToggle.setOnClickListener {
            changeCameraSetting {
                rawEnabled = !rawEnabled
                prefs.edit { putBoolean(PREF_RAW, rawEnabled) }
            }
            if (lensMode()) Toast.makeText(this, R.string.raw_zoom_off, Toast.LENGTH_SHORT).show()
        }
        binding.filterToggle.setOnClickListener {
            if (isBusy() || mode != Mode.PHOTO) return@setOnClickListener
            controlsPanel.dismissSlider()
            filterPanel.toggle()
            updateModeUi()
        }
        binding.toneToggle.setOnClickListener {
            if (mode != Mode.VIDEO) return@setOnClickListener
            controlsPanel.dismissSlider()
            audioPanel.dismiss()
            tonePanel.toggle()
            updateModeUi()
        }
        binding.micToggle.setOnClickListener {
            if (mode != Mode.VIDEO) return@setOnClickListener
            controlsPanel.dismissSlider()
            tonePanel.dismiss()
            audioPanel.toggle()
            updateModeUi()
        }
        binding.watermarkToggle.setOnClickListener {
            if (isBusy() || mode != Mode.PHOTO) return@setOnClickListener
            watermarkStyle = watermarkStyle.next()
            prefs.edit { putString(PREF_WATERMARK_STYLE, watermarkStyle.prefKey) }
            updateModeUi()
            Toast.makeText(this, watermarkStyle.toastRes, Toast.LENGTH_SHORT).show()
        }
        binding.gridToggle.setOnClickListener {
            gridMode = GridOverlayView.Mode.entries[(gridMode.ordinal + 1) % GridOverlayView.Mode.entries.size]
            binding.gridOverlay.mode = gridMode
            prefs.edit { putInt(PREF_GRID, gridMode.ordinal) }
            updateModeUi()
        }
        binding.flashToggle.setOnClickListener {
            if (!camera.flashAvailable || currentLens.front) return@setOnClickListener
            if (mode == Mode.VIDEO) {
                camera.setVideoTorch(!camera.videoTorchEnabled)
            } else {
                if (isBusy()) return@setOnClickListener
                val next = when (camera.flashMode) {
                    CameraController.FlashMode.OFF -> CameraController.FlashMode.AUTO
                    CameraController.FlashMode.AUTO -> CameraController.FlashMode.ON
                    CameraController.FlashMode.ON -> CameraController.FlashMode.OFF
                }
                camera.setFlashMode(next)
            }
            updateModeUi()
        }
        binding.aiToggle.setOnClickListener {
            if (isBusy()) return@setOnClickListener
            aiEnhanceEnabled = !aiEnhanceEnabled
            camera.aiEnhanceEnabled = aiEnhanceEnabled
            prefs.edit { putBoolean(PREF_AI_ENHANCE, aiEnhanceEnabled) }
            (framePipeline as? DualZoomPipeline)?.setAiEnhanceEnabled(aiEnhanceEnabled)
            pipeline?.setAiEnhanceEnabled(aiEnhanceEnabled)
            if (aiEnhanceEnabled) {
                lifecycleScope.launch(Dispatchers.Default) { NpuPhotoEnhancer.warmUp(applicationContext) }
            }
            updateModeUi()
            Toast.makeText(
                this,
                if (aiEnhanceEnabled) R.string.ai_on_toast else R.string.ai_off_toast,
                Toast.LENGTH_SHORT,
            ).show()
        }
        binding.hdrToggle.setOnClickListener {
            if (mode == Mode.VIDEO) {
                if (isBusy()) return@setOnClickListener
                videoHdrEnabled = !videoHdrEnabled
                camera.videoHdrEnabled = videoHdrEnabled
                prefs.edit { putBoolean(PREF_VIDEO_HDR, videoHdrEnabled) }
                val gpu = framePipeline as? DualZoomPipeline
                val blend = pipeline
                val needHlgSessionSwitch = camera.hlg10Active
                if (needHlgSessionSwitch) {
                    updateModeUi()
                    restartCamera()
                } else if (gpu != null) {
                    gpu.setHdrNrEnabled(videoHdrEnabled)
                    updateModeUi()
                } else if (blend != null) {
                    blend.setHdrNrEnabled(videoHdrEnabled)
                    updateModeUi()
                } else {
                    // Lightweight profile was on direct Camera2 video: spin up lightweight 5-tap GPU HDR.
                    updateModeUi()
                    restartCamera()
                }
            } else {
                changeCameraSetting {
                    processing = Processing.entries[(processing.ordinal + 1) % Processing.entries.size]
                    prefs.edit { putInt(PREF_PROCESSING, processing.ordinal) }
                }
            }
        }
        binding.fpsToggle.setOnClickListener {
            if (isBusy()) return@setOnClickListener
            preferredDualPair = if (preferredDualPair == VIDEO_MODE_MAIN_60) VIDEO_MODE_UW_MAIN else VIDEO_MODE_MAIN_60
            prefs.edit { putInt(PREF_DUAL_PAIR, preferredDualPair) }
            // Switching into the dedicated 60fps mode enables HDR 60fps automatically.
            if (preferredDualPair == VIDEO_MODE_MAIN_60 && !videoHdrEnabled) {
                videoHdrEnabled = true
                camera.videoHdrEnabled = true
                prefs.edit { putBoolean(PREF_VIDEO_HDR, true) }
            }
            // Start cleanly at 1x when switching between 30p and 60p.
            currentZoom = 1f
            updateModeUi()
            // MediaTek HAL needs a brief rest after closing Device 0 before reconfiguring streams.
            val restMs = if (effectiveDualZoomVideo() && preferredDualPair != VIDEO_MODE_MAIN_60) {
                PHOTO_TO_VIDEO_REST_MS
            } else {
                200L
            }
            restartCamera(restMs)
        }
        binding.eisToggle.setOnClickListener {
            if (isBusy()) return@setOnClickListener
            val swGyroMode = mode == Mode.VIDEO && !currentLens.front && !horizonLockEnabled &&
                (framePipeline is DualZoomPipeline || framePipeline is LensBlendPipeline)
            if (swGyroMode) {
                camera.videoStabilizationEnabled = !camera.videoStabilizationEnabled
                prefs.edit { putBoolean(PREF_EIS, camera.videoStabilizationEnabled) }
                applyStabilizerMode()
                updateModeUi()
            } else {
                changeCameraSetting(forceRestart = true) {
                    camera.videoStabilizationEnabled = !camera.videoStabilizationEnabled
                    prefs.edit { putBoolean(PREF_EIS, camera.videoStabilizationEnabled) }
                }
            }
        }
        binding.hlockToggle.setOnClickListener {
            if (isBusy()) return@setOnClickListener
            horizonLockEnabled = !horizonLockEnabled
            prefs.edit { putBoolean(PREF_HLOCK, horizonLockEnabled) }
            if (horizonLockEnabled) {
                currentZoom = 1f
                // Horizon Lock is dedicated to the 1x main lens (switches off 0.6x / 0.7x UW too).
                val mainLens = camera.lenses.firstOrNull { it.key == "main" }
                if (mainLens != null && !currentLens.front && currentLens != mainLens) {
                    currentLens = mainLens
                    prefs.edit { putString(PREF_LENS, mainLens.key) }
                }
                Toast.makeText(this, R.string.hlock_on_toast, Toast.LENGTH_SHORT).show()
            }
            updateModeUi()
            if (cameraStarted && mode == Mode.VIDEO && !currentLens.front) {
                val mainCamId = camera.lenses.firstOrNull { it.key == "main" }?.cameraId
                val alreadySingleMainGpu = dualStops.isEmpty() &&
                    (framePipeline is DualZoomPipeline || pipeline != null) &&
                    (!effectiveDualZoomVideo() || preferredDualPair == VIDEO_MODE_MAIN_60) &&
                    currentLens.cameraId == mainCamId
                if (alreadySingleMainGpu) {
                    // Already on single-stream 1x GPU + Hardware EIS: toggle Horizon Lock instantly.
                    val range = if (horizonLockEnabled) android.util.Range(1f, 1f) else baseVideoZoomRange
                    if (horizonLockEnabled) {
                        camera.setZoom(1f)
                        framePipeline?.setDisplayZoom(1f)
                    }
                    zoomControl.configure(currentLens, range, camera.zoom ?: 1f) { lens ->
                        camera.presetZoom(lens, camera.info.zoomRange ?: android.util.Range(1f, 1f))
                    }
                    applyStabilizerMode()
                } else {
                    val restMs = if (effectiveDualZoomVideo()) {
                        if (horizonLockEnabled) 250L else PHOTO_TO_VIDEO_REST_MS
                    } else {
                        0L
                    }
                    restartCamera(restMs)
                }
            }
        }

        val savedLens = prefs.getString(PREF_LENS, null)
        currentLens = camera.lenses.firstOrNull { it.key == savedLens }
            ?: camera.lenses.firstOrNull { it.key == "main" }
            ?: camera.lenses.first()
        if (!currentLens.front) lastBackLens = currentLens
        zoomControl = ZoomControl(
            row = binding.lensRow,
            indicator = binding.zoomIndicator,
            viewfinder = binding.viewFinder,
            lenses = camera.lenses,
            onZoom = ::applyZoom,
            onZoomSettled = ::onZoomSettled,
            onLensTap = ::onLensTap,
            prepareZoom = ::prepareZoom,
            onUserZoom = ::endZoomAssist,
            waypoint = ::zoomWaypoint,
            onTap = ::onTapToFocus,
        )

        handleLaunchIntent(intent, fromCreate = true)
        if (hasPermissions()) {
            ensureHardwareCapabilitiesProbed()
        }
        if (mode == Mode.PHOTO) {
            lifecycleScope.launch(Dispatchers.Default) {
                PhotoFilterLut.warmPack(photoFilter.pack ?: PhotoFilter.Pack.CUSTOM)
                if (aiEnhanceEnabled) NpuPhotoEnhancer.warmUp(applicationContext)
            }
        }
        updateModeUi()
        if (!hasPermissions()) permissionLauncher.launch(requiredPermissions)
    }

    /**
     * Runs as soon as runtime CAMERA permission is active (critical on fresh installs, because
     * Android hides physicalCameraIds & vendor 60fps tags prior to permission grant). Probes real
     * silicon/sensor capabilities, updates discovered lenses immediately, and activates optimal
     * default features on first install.
     */
    private fun ensureHardwareCapabilitiesProbed() {
        if (hwCapsProbedWithPermission) return
        hwCapsProbedWithPermission = true

        val discovered = camera.refreshHardwareCapabilities()
        val hasFrontAndBack = discovered.any { it.front } && discovered.any { !it.front }
        binding.cameraSwitchButton.visibility = if (hasFrontAndBack) View.VISIBLE else View.INVISIBLE

        val prefs = getPreferences(MODE_PRIVATE)
        val savedLens = prefs.getString(PREF_LENS, null)
        currentLens = discovered.firstOrNull { it.key == savedLens }
            ?: discovered.firstOrNull { it.key == "main" }
            ?: discovered.first()
        if (!currentLens.front) lastBackLens = currentLens
        if (::zoomControl.isInitialized) {
            zoomControl.updateLenses(discovered)
        }

        val probedVersion = prefs.getInt(PREF_HW_CAP_VERSION, 0)
        if (probedVersion < CURRENT_HW_CAP_VERSION) {
            val isFirstInstall = probedVersion == 0 && !prefs.contains(PREF_VIDEO_HDR) && !prefs.contains(PREF_DUAL_PAIR)
            val can60 = supportsVideo60Hdr()
            val tier = camera.hardwareSystem.tier
            if (isFirstInstall) {
                // Activate optimal features automatically on first install based on real hardware:
                if (profile.gpuVideoPipeline && tier != com.zeez.zecam.camera.HardwareCapabilities.SocTier.ENTRY) {
                    videoHdrEnabled = true
                    camera.videoHdrEnabled = true
                }
            }
            val backLabels = discovered.filter { !it.front }.map { it.label }.toMutableList()
            if (backLabels.none { it.startsWith("2") }) {
                val insertIdx = backLabels.indexOfFirst {
                    (it.removeSuffix("×").toFloatOrNull() ?: 1f) > 2.0f
                }
                if (insertIdx >= 0) backLabels.add(insertIdx, "2×") else backLabels.add("2×")
            }
            val features = buildList {
                if (can60) {
                    add(if (camera.effectiveHighFpsMaxWidth() >= 2560 && !effectiveDualZoomVideo()) "2K HDR 60fps" else "HDR 60fps")
                } else {
                    add("HDR 30fps")
                }
                if (backLabels.isNotEmpty()) {
                    add("Lensa ${backLabels.joinToString("/")}")
                }
                if (gyroStabilizer.isAvailable) {
                    add("Gyro EIS")
                }
            }.joinToString(" • ")

            prefs.edit {
                putInt(PREF_HW_CAP_VERSION, CURRENT_HW_CAP_VERSION)
                if (isFirstInstall) {
                    putBoolean(PREF_VIDEO_HDR, videoHdrEnabled)
                }
            }
            Log.i(
                TAG,
                "Hardware capability check complete: tier=$tier, 60fpsMaxW=${camera.mainBack60FpsMaxWidth}, " +
                    "uwPhys=${camera.ultraWidePhysicalId}, uw60=${camera.ultraWide60FpsSupported}, " +
                    "lenses=${discovered.map { "${it.key}:${it.cameraId}/${it.physicalId}@${it.label}" }}",
            )
            if (isFirstInstall) {
                Toast.makeText(this, getString(R.string.hw_caps_detected, features), Toast.LENGTH_LONG).show()
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleLaunchIntent(intent, fromCreate = false)
    }

    private fun handleLaunchIntent(launchIntent: Intent?, fromCreate: Boolean) {
        if (launchIntent == null) return
        val action = launchIntent.action
        val wantVideo = action == MediaStore.INTENT_ACTION_VIDEO_CAMERA ||
            action == MediaStore.ACTION_VIDEO_CAPTURE ||
            launchIntent.getStringExtra("zecam_mode") == "video"
        val forcedPair = launchIntent.getIntExtra("zecam_dual_pair", -1)
        if (forcedPair in 0..VIDEO_MODE_MAIN_60) {
            preferredDualPair = forcedPair
            getPreferences(MODE_PRIVATE).edit { putInt(PREF_DUAL_PAIR, preferredDualPair) }
            if (preferredDualPair == VIDEO_MODE_MAIN_60 && !videoHdrEnabled) {
                videoHdrEnabled = true
                camera.videoHdrEnabled = true
                getPreferences(MODE_PRIVATE).edit { putBoolean(PREF_VIDEO_HDR, true) }
            }
        }
        if (wantVideo && mode != Mode.VIDEO) {
            if (fromCreate) {
                mode = Mode.VIDEO
            } else {
                switchMode(Mode.VIDEO)
            }
        } else if (!fromCreate && forcedPair >= 0 && cameraStarted) {
            updateModeUi()
            restartCamera(200L)
        }
        val autoRecSec = launchIntent.getIntExtra("zecam_auto_record_sec", 0)
        val testUwSwitch = launchIntent.getBooleanExtra("zecam_test_uw_switch", false)
        if (autoRecSec in 1..30) {
            launchIntent.removeExtra("zecam_auto_record_sec")
            launchIntent.removeExtra("zecam_test_uw_switch")
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O_MR1) {
                setShowWhenLocked(true)
                setTurnScreenOn(true)
            }
            window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            lifecycleScope.launch {
                var tries = 0
                while (tries++ < 40 && !(cameraStarted && !awaitingFirstFrame && mode == Mode.VIDEO && binding.shutterButton.isEnabled)) {
                    delay(100)
                }
                if (mode == Mode.VIDEO && videoRecorder?.isRecording != true && cameraStarted) {
                    toggleRecording()
                    if (testUwSwitch && autoRecSec >= 5) {
                        delay(1400L)
                        // Smoothly animate 1.0x -> 0.6x over 450ms, hold 1.6s, then animate 0.6x -> 1.0x over 550ms
                        val uwStop = baseVideoZoomRange?.lower ?: 0.6f
                        for (i in 1..15) {
                            val t = i / 15f
                            applyZoom(1.0f + (uwStop - 1.0f) * t)
                            delay(30L)
                        }
                        delay(1600L)
                        for (i in 1..18) {
                            val t = i / 18f
                            applyZoom(uwStop + (1.0f - uwStop) * t)
                            delay(30L)
                        }
                        delay(1000L)
                    } else {
                        delay(autoRecSec * 1000L)
                    }
                    if (videoRecorder?.isRecording == true) stopRecording()
                }
            }
        }
    }

    override fun onResume() {
        super.onResume()
        orientationListener.enable()
        startCameraIfReady()
        refreshGalleryThumb()
    }

    override fun onPause() {
        orientationListener.disable()
        stopCamera()
        super.onPause()
    }

    override fun onDestroy() {
        gyroStabilizer.release()
        videoRecorder?.release()
        camera.release()
        saver.release()
        super.onDestroy()
    }

    override fun onKeyDown(keyCode: Int, event: KeyEvent): Boolean {
        if (keyCode == KeyEvent.KEYCODE_VOLUME_UP || keyCode == KeyEvent.KEYCODE_VOLUME_DOWN) {
            if (event.repeatCount == 0 && cameraStarted && binding.shutterButton.isEnabled) {
                binding.shutterButton.performClick()
            }
            return true
        }
        return super.onKeyDown(keyCode, event)
    }

    override fun onKeyUp(keyCode: Int, event: KeyEvent): Boolean {
        if (keyCode == KeyEvent.KEYCODE_VOLUME_UP || keyCode == KeyEvent.KEYCODE_VOLUME_DOWN) {
            return true
        }
        return super.onKeyUp(keyCode, event)
    }

    private fun hasPermissions() = requiredPermissions.all(::isGranted)

    private fun isGranted(permission: String) =
        ContextCompat.checkSelfPermission(this, permission) == PackageManager.PERMISSION_GRANTED

    private fun supportsVideo60Hdr(): Boolean =
        profile.video60HdrMode ||
            (profile.gpuVideoPipeline &&
                camera.supports60FpsVideo() &&
                !camera.hfpsRefused)

    /**
     * Hardware-adaptive GPU tier for UNIVERSAL devices:
     *  - FLAGSHIP SoCs (Snapdragon 8 Gen 2/3/Elite, Dimensity 9200-9500, Tensor G3-G5, Exynos 2400/2500):
     *    full 60Hz viewfinder, full 2K60/1080p60 GPU HDR, and dual-stream probing.
     *  - MIDRANGE / ENTRY SoCs: lightweight direct Camera2 SDR + on-demand single-pass GPU HDR/HLOCK
     *    with 30Hz viewfinder during 60fps encode.
     */
    private fun effectiveLightweightGpu(): Boolean =
        if (profile.id == DeviceProfile.Id.UNIVERSAL) {
            camera.hardwareSystem.tier != com.zeez.zecam.camera.HardwareCapabilities.SocTier.FLAGSHIP
        } else {
            profile.lightweightGpuOnly
        }

    /**
     * Enables simultaneous dual physical streams (0.6x+1x / 1x+5x) on Xiaomi 15T Pro AND on any
     * UNIVERSAL flagship Android phone with logical multi-camera (auto-falls back via [dualRefused]
     * if that vendor HAL disallows concurrent physical outputs).
     */
    private fun effectiveDualZoomVideo(): Boolean =
        profile.dualZoomVideo ||
            (profile.id == DeviceProfile.Id.UNIVERSAL &&
                Build.VERSION.SDK_INT >= Build.VERSION_CODES.P &&
                camera.hardwareSystem.tier == com.zeez.zecam.camera.HardwareCapabilities.SocTier.FLAGSHIP &&
                camera.ultraWidePhysicalId != null)

    private fun isBusy() = videoRecorder?.isRecording == true || captureJob?.isActive == true

    /**
     * RAW needs the physical-lens path (a logical RAW can't follow the HAL's lens switches),
     * so with RAW on, zoom is off and lenses are picked directly. Photo mode only.
     */
    private fun lensMode() = mode == Mode.PHOTO && rawEnabled && processing == Processing.NONE

    /** Runs [change]; rebuilds the camera if it changed which pipeline is needed. */
    private fun changeCameraSetting(forceRestart: Boolean = false, change: () -> Unit) {
        if (isBusy()) return
        val before = lensMode()
        change()
        updateModeUi()
        if (lensMode() != before) {
            if (lensMode()) {
                // Lens mode picks the lens whose framing the zoom was closest to.
                if (!currentLens.front) currentLens = zoomControl.lensFor(currentZoom ?: 1f)
            } else {
                currentZoom = null // back to zoom mode: start at that lens's preset
            }
        }
        if (forceRestart || lensMode() != before) restartCamera()
    }

    private fun applyZoom(zoom: Float) {
        val pending = pendingPairSwitch
        if (pending != null) {
            val reached = if (pending.zoomingIn) zoom >= pending.triggerZoom else zoom <= pending.triggerZoom
            if (reached) {
                pendingPairSwitch = null
                usePair(pending.targetPair) {}
            }
        } else if (framePipeline is DualZoomPipeline && dualStops.size >= 3) {
            // Flexible 1x hub for manual pinch/dial zooming across all 3 lenses (even mid-recording):
            // Pair 0 (0.6x + 1x) swaps to Pair 1 (1x + 5x) as zoom rises past 1.15x;
            // Pair 1 (1x + 5x) swaps back to Pair 0 (0.6x + 1x) when zooming below 1x.
            val mainStop = dualStops[1].first
            if (dualPair == 0 && zoom >= mainStop * DUAL_PINCH_UP_FACTOR) {
                usePair(1) {}
            } else if (dualPair == 1 && zoom < mainStop * PAIR_TOLERANCE) {
                usePair(0) {}
            }
        }
        framePipeline?.setDisplayZoom(zoom)
        // During a lead the camera is already at the target; only the picture animates. After
        // preparing a wider lens, don't let the animation's first steps send it back.
        if (leadTarget == null) camera.setZoom(zoomCeiling?.let { minOf(zoom, it) } ?: zoom)
    }

    /**
     * Flexible 1x dual-pair orchestrator for preset lens taps (0.6x / 1x / 5x):
     *  - Within the active pair (0.6x <-> 1x on Pair 0, or 1x <-> 5x on Pair 1): both physical
     *    lenses are already streaming live, so the transition starts in 0 ms with zero HAL stall.
     *  - Crossing out of 1x into the other pair (e.g. 1x -> 5x or 0.6x -> 5x while on Pair 0,
     *    or 5x -> 0.6x while on Pair 1): swaps the dormant partner in the background while 1x
     *    continues zooming smoothly, so the target lens is already live & aligned before the blend.
     */
    private fun prepareZoom(from: Float, to: Float, start: (minDurationMs: Long) -> Unit) {
        pendingPairSwitch = null
        if (framePipeline !is DualZoomPipeline || dualStops.size < 3) {
            // Single-stream logical 60fps HDR (1x -> 0.6x Ultra-Wide): wake physical UW sensor
            // right below 1.0x (~0.985x) while 1x keeps streaming 60.0 fps, holding zoomCeiling so
            // the S-curve animation's first frames never send zoom back to >= 1.0x.
            val uwPhysId = camera.ultraWidePhysicalId
            if (dualStops.isEmpty() && uwPhysId != null && from >= 0.99f && to < 0.95f) {
                zoomCeiling = SINGLE_60_UW_WAKE_ZOOM
                camera.prepareLens(uwPhysId, SINGLE_60_UW_WAKE_ZOOM, SINGLE_60_UW_WAKE_TIMEOUT_MS) {
                    start(0L)
                }
                return
            }
            start(0L)
            return
        }
        val mainStop = dualStops[1].first
        val teleStop = dualStops[2].first

        // Already streaming both lenses needed for this move -> 0 ms instant dual-stream blend!
        if (dualPairCovers(from, to)) {
            start(0L)
            return
        }

        if (to > from && dualPair == 0) {
            // Pair 0 (0.6x + 1x) moving up toward 5x:
            if (from >= mainStop * 0.96f) {
                // Already on 1x: swap 0.6x -> 5x immediately while 1x zooms smoothly up to 4.6x.
                usePair(1) {}
                start(DUAL_IN_PAIR_SWITCH_MIN_MS)
            } else {
                // Starting on 0.6x -> 5x: glide 0.6x -> 1x live on Pair 0, then swap to Pair 1
                // right after entering 1x (~1.08x) so 5x is live & aligned well before 4.6x.
                pendingPairSwitch = PendingPairSwitch(
                    targetPair = 1,
                    triggerZoom = mainStop * DUAL_IN_SWITCH_FACTOR,
                    zoomingIn = true,
                )
                start(DUAL_CROSS_PAIR_MIN_MS)
            }
            return
        }

        if (to < from && dualPair == 1) {
            // Pair 1 (1x + 5x) moving down toward 0.6x:
            if (from >= mainStop * 1.35f) {
                // Starting on 5x (or > 1.35x) -> 0.6x: blend 5x -> 1x cleanly on Pair 1, then swap
                // 5x -> 0.6x right at ~4.25x while 1x glides down to 1.0x so 0.6x is already live.
                pendingPairSwitch = PendingPairSwitch(
                    targetPair = 0,
                    triggerZoom = minOf(from * 0.92f, teleStop * DUAL_OUT_SWITCH_FACTOR),
                    zoomingIn = false,
                )
                start(DUAL_CROSS_PAIR_MIN_MS)
            } else {
                // Sitting at 1x on Pair 1 and tapping 0.6x: wake 0.6x while holding crisp 1x,
                // then glide straight into 0.6x in one unbroken live motion.
                usePair(0) { start(0L) }
            }
            return
        }

        start(0L)
    }

    /** Continuous one-motion S-curve glide across all lenses without pausing at intermediate stops. */
    private fun zoomWaypoint(from: Float, to: Float): Float? = null

    /** Back lenses by zoom: each lens's own zoom and its physical camera. */
    private fun lensStops(): List<Pair<Float, String>> {
        val range = camera.info.zoomRange ?: return emptyList()
        return camera.lenses.filter { !it.front }.mapNotNull { lens ->
            val physicalId = lens.physicalId ?: camera.mainPhysicalId ?: return@mapNotNull null
            camera.presetZoom(lens, range) to physicalId
        }.distinctBy { it.second }.sortedBy { it.first }
    }

    /** Dual-lens video: the pair (index of its wider lens) that shows [zoom]. */
    private fun pairAt(zoom: Float): Int =
        dualStops.indexOfLast { zoom >= it.first * PAIR_TOLERANCE }.coerceIn(0, dualStops.size - 2)

    /** Whether the currently streaming [dualPair] already covers zooming between [a] and [b]. */
    private fun dualPairCovers(a: Float, b: Float): Boolean {
        val low = minOf(a, b)
        val high = maxOf(a, b)
        val last = dualStops.size - 2
        val pairUpper = if (dualPair == 0 && dualStops.size >= 3) {
            // Pair 0 (0.6x + 1x) renders 1x..2x digitally from the live 1x Main sensor with 0ms
            // stall (5x Tele doesn't crossfade in until 4.0x), avoiding unnecessary session swaps.
            maxOf(dualStops[dualPair + 1].first / PAIR_TOLERANCE, DUAL_PAIR0_COVER_MAX)
        } else {
            dualStops[dualPair + 1].first / PAIR_TOLERANCE
        }
        return (dualPair == 0 || low >= dualStops[dualPair].first * PAIR_TOLERANCE) &&
            (dualPair == last || high <= pairUpper)
    }

    /** The pair a zoom from [a] to [b] needs: the streaming one if it covers that, else the one around the middle. */
    private fun pairFor(a: Float, b: Float): Int =
        if (dualPairCovers(a, b)) dualPair else pairAt(kotlin.math.sqrt(minOf(a, b) * maxOf(a, b)))

    private fun dualStreams(zoomer: DualZoomPipeline, pair: Int) =
        listOf(zoomer.surface(pair) to dualStops[pair].second, zoomer.surface(pair + 1) to dualStops[pair + 1].second)

    /**
     * Dual-lens video: streams pair [index] (if it isn't already), then runs [ready] once both its
     * lenses send frames. Meanwhile the picture holds the lens both pairs share.
     */
    private fun usePair(index: Int, ready: () -> Unit) {
        val zoomer = framePipeline as? DualZoomPipeline ?: return ready()
        val switching = pairJob?.isActive == true
        if (index == dualPair && !switching) return ready()
        pairWaiters += ready
        if (index == dualPair) return
        dualPair = index
        pairJob?.cancel()
        pairJob = lifecycleScope.launch {
            try {
                val live = CompletableDeferred<Unit>()
                gyroStabilizer.resetEisState()
                zoomer.setPair(index) { live.complete(Unit) }
                camera.switchDualPair(dualStreams(zoomer, index))
                if (withTimeoutOrNull(PAIR_LIVE_TIMEOUT_MS) { live.await() } == null) {
                    Log.w(TAG, "Lens pair $index sent no frames in ${PAIR_LIVE_TIMEOUT_MS} ms")
                }
                val waiting = pairWaiters.toList()
                pairWaiters.clear()
                // After this job ends, so a waiter sees the switch finished.
                binding.root.post { waiting.forEach { it() } }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Lens pair $index refused, falling back to the single camera", e)
                dualRefused = true
                pairWaiters.clear()
                onCameraLost(e.message ?: "lens pair")
            }
        }
    }

    /** Whether zooming in from [from] to [to] reaches the main or the tele lens. */
    private fun crossesLensSwitch(from: Float, to: Float): Boolean =
        lensStops().drop(1).any { (stop, _) -> from < stop * LENS_SWITCH_TOLERANCE && to >= stop * LENS_SWITCH_TOLERANCE }

    /** Ends what prepareZoom set up for a preset animation (on arrival, or when the user takes over). */
    private fun endZoomAssist() {
        pendingPairSwitch = null
        zoomCeiling = null
        if (leadTarget == null) return
        leadTarget = null
        pipeline?.endLead(leadLens)
        leadLens = null
    }

    private fun onZoomSettled(zoom: Float) {
        endZoomAssist()
        currentZoom = zoom
        if (!currentLens.front) currentLens = zoomControl.lensFor(zoom)
        getPreferences(MODE_PRIVATE).edit { putString(PREF_LENS, currentLens.key) }
    }

    /** A lens button that needs a different camera, a different dual video pair, or any lens in RAW lens mode. */
    private fun onLensTap(lens: Lens) {
        if (isBusy()) return
        val zoomMode = cameraStarted && camera.zoom != null
        if (zoomMode && !lens.front && !currentLens.front && lens.cameraId == currentLens.cameraId) {
            if (mode == Mode.VIDEO && framePipeline is DualZoomPipeline) {
                // Tapped a lens outside the active dual pair (e.g. 5x while in 0.6-1x): switch pair cleanly.
                preferredDualPair = if (lens.zoomFactor < 1f) 0 else 1
                currentLens = lens
                currentZoom = null
                getPreferences(MODE_PRIVATE).edit {
                    putInt(PREF_DUAL_PAIR, preferredDualPair)
                    putString(PREF_LENS, lens.key)
                }
                updateModeUi()
                restartCamera()
                return
            }
            Toast.makeText(this, getString(R.string.fps_not_supported, lens.label, CameraController.DEFAULT_VIDEO_FPS), Toast.LENGTH_SHORT).show()
            return
        }
        currentLens = lens
        currentZoom = null
        getPreferences(MODE_PRIVATE).edit { putString(PREF_LENS, lens.key) }
        restartCamera()
    }

    private fun switchMode(target: Mode) {
        if (isBusy() || mode == target) return
        mode = target
        if (mode == Mode.VIDEO && !isGranted(Manifest.permission.RECORD_AUDIO)) {
            audioPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
        }
        if (mode == Mode.PHOTO) {
            lifecycleScope.launch(Dispatchers.Default) {
                PhotoFilterLut.warmPack(photoFilter.pack ?: PhotoFilter.Pack.CUSTOM)
                if (aiEnhanceEnabled) NpuPhotoEnhancer.warmUp(applicationContext)
            }
        }
        updateModeUi()
        // MediaTek dual-physical-stream devices (e.g. Xiaomi 15T Pro) need a brief rest after
        // closing a logical photo session; lightweight direct-video devices switch immediately.
        if (effectiveDualZoomVideo() && mode == Mode.VIDEO && cameraStarted && !currentLens.front) {
            showTransitionCover()
            val main = camera.mainPhysicalId
            val zoom = camera.zoom
            if (main != null && zoom != null && zoom < DUAL_MIN_ZOOM) {
                camera.prepareLens(main, 1f, LENS_PREPARE_TIMEOUT_MS) {
                    stopCamera()
                    binding.viewFinder.postDelayed({
                        if (lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED) && mode == Mode.VIDEO) {
                            startCameraIfReady()
                        }
                    }, LOGICAL_TO_DUAL_REST_MS)
                }
            } else {
                stopCamera()
                binding.viewFinder.postDelayed({
                    if (lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED) && mode == Mode.VIDEO) {
                        startCameraIfReady()
                    }
                }, PHOTO_TO_VIDEO_REST_MS)
            }
            return
        }
        restartCamera()
    }

    private fun toggleFrontBack() {
        if (isBusy()) return
        val target = if (currentLens.front) {
            lastBackLens ?: camera.lenses.firstOrNull { !it.front && it.physicalId == null }
                ?: camera.lenses.firstOrNull { !it.front }
        } else {
            lastBackLens = currentLens
            camera.lenses.firstOrNull { it.front }
        } ?: return
        currentLens = target
        currentZoom = null
        getPreferences(MODE_PRIVATE).edit { putString(PREF_LENS, currentLens.key) }
        updateModeUi()
        restartCamera()
    }

    private fun setModeSwitchEnabled(enabled: Boolean) {
        binding.modePhotoTab.isEnabled = enabled
        binding.modeVideoTab.isEnabled = enabled
        binding.cameraSwitchButton.isEnabled = enabled
        binding.modeBar.alpha = if (enabled) 1f else 0.4f
        binding.cameraSwitchButton.alpha = if (enabled) 1f else 0.4f
    }

    private fun openGallery() {
        val uri = lastMediaUri
        val intent = if (uri != null) {
            Intent(Intent.ACTION_VIEW).apply {
                setDataAndType(uri, lastMediaMime)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
        } else {
            Intent(Intent.ACTION_VIEW, MediaStore.Images.Media.EXTERNAL_CONTENT_URI)
        }
        runCatching { startActivity(intent) }.onFailure {
            Toast.makeText(this, R.string.gallery_empty, Toast.LENGTH_SHORT).show()
        }
    }

    private fun onMediaSaved(uri: Uri, mime: String) {
        lastMediaUri = uri
        lastMediaMime = mime
        refreshGalleryThumb()
    }

    private fun refreshGalleryThumb() {
        lifecycleScope.launch {
            val result = withContext(Dispatchers.IO) {
                val target = lastMediaUri?.let { it to lastMediaMime } ?: findLatestMedia()
                if (target == null) return@withContext null
                val (uri, mime) = target
                val thumb = loadThumb(uri)
                Triple(uri, mime, thumb)
            }
            if (result != null) {
                val (uri, mime, thumb) = result
                lastMediaUri = uri
                lastMediaMime = mime
                if (thumb != null) {
                    binding.galleryButton.scaleType = ImageView.ScaleType.CENTER_CROP
                    binding.galleryButton.setImageBitmap(thumb)
                } else {
                    binding.galleryButton.scaleType = ImageView.ScaleType.CENTER_INSIDE
                    binding.galleryButton.setImageResource(R.drawable.ic_gallery)
                }
            }
        }
    }

    private fun findLatestMedia(): Pair<Uri, String>? {
        val resolver = contentResolver
        val bestImage = queryLatest(
            resolver,
            MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
            MediaStore.Images.Media._ID,
            MediaStore.Images.Media.DATE_ADDED,
        )
        val bestVideo = queryLatest(
            resolver,
            MediaStore.Video.Media.EXTERNAL_CONTENT_URI,
            MediaStore.Video.Media._ID,
            MediaStore.Video.Media.DATE_ADDED,
        )
        return when {
            bestImage == null && bestVideo == null -> null
            bestVideo == null -> bestImage!!.first to "image/*"
            bestImage == null -> bestVideo.first to "video/*"
            bestVideo.second >= bestImage.second -> bestVideo.first to "video/*"
            else -> bestImage.first to "image/*"
        }
    }

    private fun queryLatest(
        resolver: android.content.ContentResolver,
        collection: Uri,
        idCol: String,
        dateCol: String,
    ): Pair<Uri, Long>? {
        val projection = arrayOf(idCol, dateCol)
        return runCatching {
            resolver.query(collection, projection, null, null, "$dateCol DESC")?.use { cursor ->
                if (!cursor.moveToFirst()) return@use null
                val id = cursor.getLong(0)
                val date = cursor.getLong(1)
                Uri.withAppendedPath(collection, id.toString()) to date
            }
        }.getOrNull()
    }

    private fun loadThumb(uri: Uri): Bitmap? = runCatching {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            contentResolver.loadThumbnail(uri, android.util.Size(128, 128), null)
        } else {
            null
        }
    }.getOrNull()

    /**
     * The camera died after opening (on this phone: the MediaTek camerahalserver aborting and
     * restarting). Reopen once the service is back, but not in a loop if it keeps dying.
     */
    private fun onCameraLost(reason: String) {
        if (!cameraStarted) return
        // If the HAL aborted right after we requested hardware VHDR/AINR keys, disable those
        // vendor keys so recovery succeeds with GPU Smart HDR + Temporal NR.
        if (mode == Mode.VIDEO && videoHdrEnabled && (camera.hwVhdrRequested || camera.hwAinrRequested)) {
            camera.hwVideoHdrRefused = true
            Log.w(TAG, "Hardware VHDR/AINR refused by HAL ($reason), falling back to GPU HDR+TNR")
        }
        if (mode == Mode.VIDEO && camera.hlg10Active) {
            camera.hlg10Refused = true
            Log.w(TAG, "10-bit HLG10 video lost ($reason), falling back to 8-bit GPU HDR")
        } else if (mode == Mode.VIDEO && camera.hfps60Requested) {
            camera.hfpsRefused = true
            Log.w(TAG, "MediaTek HFPS 60fps refused by HAL ($reason), falling back to 30fps")
        }
        val now = SystemClock.elapsedRealtime()
        val canRetry = now - lastRecoveryMs > RECOVERY_COOLDOWN_MS
        Toast.makeText(
            this,
            getString(if (canRetry) R.string.camera_recovering else R.string.camera_error, reason),
            Toast.LENGTH_LONG,
        ).show()
        if (!canRetry) {
            stopCamera()
            return
        }
        lastRecoveryMs = now
        showTransitionCover()
        stopCamera()
        binding.viewFinder.postDelayed({
            if (lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)) startCameraIfReady()
        }, RECOVERY_DELAY_MS)
    }

    /** Rebuilds the camera behind a blurred freeze-frame that fades out on the first new frame. */
    private fun restartCamera(restMs: Long = 0L) {
        showTransitionCover()
        stopCamera()
        if (restMs > 0L) {
            binding.viewFinder.postDelayed({
                if (lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)) startCameraIfReady()
            }, restMs)
        } else {
            startCameraIfReady()
        }
    }

    private fun showTransitionCover() {
        if (binding.hdrViewFinder.visibility == View.VISIBLE) return
        val finder = binding.viewFinder
        if (!finder.isAvailable || finder.width == 0) return
        val frame = finder.getBitmap(finder.width / 4, finder.height / 4) ?: return
        binding.transitionCover.apply {
            updateLayoutParams {
                width = finder.width
                height = finder.height
            }
            setImageBitmap(frame)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                setRenderEffect(RenderEffect.createBlurEffect(COVER_BLUR_PX, COVER_BLUR_PX, Shader.TileMode.CLAMP))
            }
            animate().cancel()
            alpha = 1f
            visibility = View.VISIBLE
        }
    }

    private fun hideTransitionCover() {
        val cover = binding.transitionCover
        if (cover.visibility != View.VISIBLE) return
        cover.animate().alpha(0f).setDuration(COVER_FADE_MS).withEndAction {
            cover.visibility = View.GONE
            cover.setImageDrawable(null)
        }.start()
    }

    private fun updateModeUi() {
        val video = mode == Mode.VIDEO
        val accent = ContextCompat.getColor(this, R.color.accent)
        val inactive = ContextCompat.getColor(this, R.color.value_auto)
        binding.modePhotoTab.setTextColor(if (!video) accent else inactive)
        binding.modeVideoTab.setTextColor(if (video) accent else inactive)

        binding.rawToggle.visibility = if (!video) View.VISIBLE else View.GONE
        binding.rawToggle.isSelected = rawEnabled
        // HDR/MFNR output a merged JPEG only, so RAW is greyed out while they're on.
        binding.rawToggle.alpha = if (processing != Processing.NONE) 0.35f else 1f
        if (video) {
            filterPanel.dismiss()
        } else {
            tonePanel.dismiss()
            audioPanel.dismiss()
        }
        val filterActive = photoFilter != PhotoFilter.NONE && photoFilterStrength > 0.01f
        binding.filterToggle.visibility = if (!video) View.VISIBLE else View.GONE
        binding.filterToggle.isSelected = filterActive || filterPanel.isOpen
        binding.filterToggle.setText(if (filterActive) photoFilter.labelRes else R.string.filter_chip)
        binding.watermarkToggle.visibility = if (!video) View.VISIBLE else View.GONE
        binding.watermarkToggle.isSelected = watermarkStyle != PhotoWatermark.Style.NONE
        binding.watermarkToggle.setText(watermarkStyle.chipLabelRes)
        binding.gridToggle.setText(gridMode.labelRes)
        binding.gridToggle.isSelected = gridMode != GridOverlayView.Mode.OFF
        val showFlash = !currentLens.front && camera.flashAvailable
        binding.flashToggle.visibility = if (showFlash) View.VISIBLE else View.GONE
        if (showFlash) {
            if (video) {
                binding.flashToggle.setText(if (camera.videoTorchEnabled) R.string.flash_on else R.string.flash_off)
                binding.flashToggle.isSelected = camera.videoTorchEnabled
            } else {
                binding.flashToggle.setText(
                    when (camera.flashMode) {
                        CameraController.FlashMode.OFF -> R.string.flash_off
                        CameraController.FlashMode.AUTO -> R.string.flash_auto
                        CameraController.FlashMode.ON -> R.string.flash_on
                    },
                )
                binding.flashToggle.isSelected = camera.flashMode != CameraController.FlashMode.OFF
            }
        }
        val nativeHlgActive = video && camera.hlg10Active
        binding.aiToggle.visibility = if (!video || (!currentLens.front && profile.gpuVideoPipeline && !nativeHlgActive)) View.VISIBLE else View.GONE
        binding.aiToggle.isSelected = aiEnhanceEnabled
        binding.micToggle.visibility = if (video) View.VISIBLE else View.GONE
        binding.micToggle.text = audioTuning.mode.chipLabel
        binding.micToggle.isSelected = audioTuning.isEnabled || audioPanel.isOpen
        binding.toneToggle.visibility = if (video && !currentLens.front && profile.gpuVideoPipeline && !nativeHlgActive) View.VISIBLE else View.GONE
        binding.toneToggle.isSelected = !toneTuning.isDefault || tonePanel.isOpen
        binding.hdrToggle.visibility = if (!video || (!currentLens.front && profile.gpuVideoPipeline)) View.VISIBLE else View.GONE
        binding.hdrToggle.isSelected = if (video) videoHdrEnabled else processing != Processing.NONE
        binding.hdrToggle.setText(if (video) R.string.hdr else processing.label)

        val can60Hdr = supportsVideo60Hdr()
        val dualCapable = effectiveDualZoomVideo()
        binding.fpsToggle.visibility =
            if (video && !currentLens.front && (dualCapable || can60Hdr)) View.VISIBLE else View.GONE
        val isDual60 = dualCapable && !horizonLockEnabled && !dualRefused &&
            camera.ultraWide60FpsSupported && !camera.hfpsRefused
        val canDual2k60 = isDual60 && !dual2kRefused && camera.effectiveHighFpsMaxWidth() >= 2560
        val is2k60 = (canDual2k60 || !isDual60) && camera.effectiveHighFpsMaxWidth() >= 2560 && !camera.hfpsRefused
        binding.fpsToggle.setText(
            when (preferredDualPair) {
                VIDEO_MODE_MAIN_60 -> when {
                    is2k60 && nativeHlgActive -> R.string.video_2k_60_hlg10
                    is2k60 && videoHdrEnabled -> R.string.video_2k_60_hdr
                    is2k60 -> R.string.video_2k_60_sdr
                    videoHdrEnabled -> R.string.video_60_hdr
                    else -> R.string.video_60_sdr
                }
                else -> if (videoHdrEnabled) R.string.video_30_hdr else R.string.video_30_sdr
            },
        )
        binding.fpsToggle.isSelected = true
        binding.eisToggle.visibility = if (video) View.VISIBLE else View.GONE
        binding.eisToggle.isSelected = camera.videoStabilizationEnabled
        binding.hlockToggle.visibility =
            if (video && !currentLens.front && profile.horizonLockSupported && gyroStabilizer.isHorizonLockAvailable) {
                View.VISIBLE
            } else {
                View.GONE
            }
        binding.hlockToggle.isSelected = horizonLockEnabled

        binding.shutterButton.setBackgroundResource(
            if (video) R.drawable.record_button else R.drawable.shutter_button
        )
        applyOptimalDisplayRefreshRate()
    }

    /**
     * Locks display refresh rate in Video mode to an exact integer multiple of 30/60 fps (120 Hz
     * if available at current physical resolution, else 60 Hz) so HyperOS 4 AdaptiveSync never
     * runs at 144 Hz (2.4x pulldown judder) or drops to 90 Hz (1.5x pulldown judder after 3s idle).
     */
    private fun applyOptimalDisplayRefreshRate() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return
        runCatching {
            val disp = display ?: return
            val cur = disp.mode
            val attrs = window.attributes
            val targetId = if (mode == Mode.VIDEO) {
                val sameRes = disp.supportedModes.filter {
                    it.physicalWidth == cur.physicalWidth && it.physicalHeight == cur.physicalHeight
                }
                val mode120 = sameRes.firstOrNull { kotlin.math.abs(it.refreshRate - 120f) < 1.2f }
                val mode60 = sameRes.firstOrNull { kotlin.math.abs(it.refreshRate - 60f) < 1.2f }
                (mode120 ?: mode60)?.modeId ?: 0
            } else {
                0
            }
            if (attrs.preferredDisplayModeId != targetId) {
                attrs.preferredDisplayModeId = targetId
                window.attributes = attrs
            }
        }
    }

    private fun startCameraIfReady() {
        if (cameraStarted || !hasPermissions() || !binding.viewFinder.isAvailable) return
        ensureHardwareCapabilitiesProbed()
        cameraStarted = true

        cameraJob = lifecycleScope.launch {
            var triedHlg10 = false
            try {
                val liteGpu = effectiveLightweightGpu()
                val dualCapable = effectiveDualZoomVideo()
                val want60 = supportsVideo60Hdr() && mode == Mode.VIDEO && !currentLens.front &&
                    preferredDualPair == VIDEO_MODE_MAIN_60
                val wantHlock = profile.horizonLockSupported && mode == Mode.VIDEO && !currentLens.front &&
                    horizonLockEnabled && gyroStabilizer.isHorizonLockAvailable
                val wantSwGyroForNoHwEis = mode == Mode.VIDEO && !currentLens.front &&
                    camera.isNoHwEisCamera(currentLens.cameraId) && camera.videoStabilizationEnabled
                val wantLiteGpu = liteGpu && profile.gpuVideoPipeline &&
                    mode == Mode.VIDEO && !currentLens.front &&
                    (videoHdrEnabled || wantHlock || wantSwGyroForNoHwEis)
                val mainCamId = camera.lenses.firstOrNull { it.key == "main" }?.cameraId
                val isStandaloneUw = !currentLens.front && mainCamId != null &&
                    currentLens.cameraId != mainCamId && currentLens.zoomFactor < 0.95f
                val allowUwIn60 = want60 && !wantHlock && !camera.hfpsRefused &&
                    (camera.ultraWide60FpsSupported || (isStandaloneUw && camera.standaloneUw60FpsSupported))
                // Simultaneous Dual Physical Stream (0.6x UW + 1x Main) at 60fps on flagship devices!
                // Both sensors stream together at 1080p60 so OpenCV phaseCorrelate continuously
                // centers 0.6x onto 1x with calibrated scale & color match and smooth 0.86x..0.96x blend.
                val wantDual60 = want60 && !wantHlock && camera.ultraWide60FpsSupported &&
                    !camera.hfpsRefused && !isStandaloneUw && dualCapable && DUAL_ZOOM_ENABLED && !dualRefused
                if (wantHlock && !currentLens.front && currentLens.key != "main") {
                    camera.lenses.firstOrNull { it.key == "main" }?.let { currentLens = it }
                } else if (want60 && !currentLens.front && currentLens.zoomFactor > 1.05f) {
                    // 5x Tele belongs to 30p dual-zoom; reset 5x to 1x while preserving 0.6x or 1x in 60p HDR.
                    camera.lenses.firstOrNull { it.key == "main" }?.let { currentLens = it }
                } else if (want60 && !allowUwIn60 && !isStandaloneUw && !currentLens.front && currentLens.key != "main") {
                    camera.lenses.firstOrNull { it.key == "main" }?.let { currentLens = it }
                }
                val wantMainDefault60 = profile.mainVideoTargetFps >= CameraController.HIGH_VIDEO_FPS &&
                    mode == Mode.VIDEO && !currentLens.front && currentLens.key == "main"
                // 30fps multi-lens video uses LensBlendPipeline when dual-physical is disabled on flagship,
                // while 60fps / lightweight profiles use DualZoomPipeline.
                val wantBlend30 = !dualCapable && !liteGpu &&
                    profile.gpuVideoPipeline && mode == Mode.VIDEO && !currentLens.front && !want60
                val wantSingleMain = (want60 && !wantDual60) || wantLiteGpu || (wantHlock && !wantBlend30)
                val reqFps = if (want60 || wantMainDefault60) CameraController.HIGH_VIDEO_FPS else CameraController.DEFAULT_VIDEO_FPS
                val willUseGpuVideo = mode == Mode.VIDEO && !currentLens.front && profile.gpuVideoPipeline &&
                    (wantSingleMain || wantDual60 || wantBlend30 || (dualCapable && DUAL_ZOOM_ENABLED && !dualRefused))
                val wantDual2k60 = wantDual60 && !dual2kRefused && camera.effectiveHighFpsMaxWidth() >= 2560
                // Bypass HAL EIS whenever our GPU video pipeline + gyroscope is available so our
                // critically-damped 3D Quaternion + Per-Scanline Homography GyroStabilizer runs with
                // OIS=OFF (1:1 IMU sync). Budget universal phones without a gyro keep native HW EIS/OIS.
                val info = camera.select(
                    currentLens,
                    lensMode(),
                    mode == Mode.VIDEO,
                    reqFps,
                    if (wantHlock) 1f else currentZoom,
                    allowVendorVideo = !want60,
                    preferPreviewEis = !willUseGpuVideo && mode == Mode.VIDEO && !dualCapable,
                    disableHwEis = willUseGpuVideo && gyroStabilizer.isAvailable,
                    maxVideoWidthOverride = if (wantDual60 && !wantDual2k60) CameraController.VIDEO_MAX_WIDTH else null,
                )
                updateModeUi()
                controlsPanel.bind(camera.capabilities)
                // Video can't expose longer than one frame.
                controlsPanel.setMaxExposure(if (mode == Mode.VIDEO) 1_000_000_000L / info.videoFps else null)
                camera.applySettings(controlsPanel.settings)

                // Note: MediaTek's public Camera2 HLG10 HAL on Xiaomi 15T Pro outputs SDR-gamma
                // pixels mistagged as BT.2020 HLG (causing crushed black shadows, blown highlights,
                // and neon blue in Gallery). Route HDR60 through our calibrated Rec.709 GPU
                // pipeline instead (100% consistent Preview = Gallery = Instagram, with live TONE tuning).
                val wantHlg10 = false
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    window.colorMode = if (wantHlg10) ActivityInfo.COLOR_MODE_HDR else ActivityInfo.COLOR_MODE_DEFAULT
                }
                val allStops = if (info.zoomRange != null) lensStops() else emptyList()
                // In 60fps dual mode, stream only [0.6x UW, 1x Main] (both support native 60fps).
                val stops = if (wantDual60) allStops.take(2) else allStops
                val dual = dualCapable && DUAL_ZOOM_ENABLED && !dualRefused && !wantHlg10 && mode == Mode.VIDEO &&
                    !currentLens.front && !wantSingleMain && !info.vendorVideo &&
                    (wantDual60 || info.videoFps == CameraController.DEFAULT_VIDEO_FPS) && stops.size >= 2
                if (!dual) dualStops = emptyList()
                val singleMainPipeline = profile.gpuVideoPipeline && wantSingleMain && !wantHlg10 && mode == Mode.VIDEO &&
                    !currentLens.front && info.zoomRange != null
                val initZoomForPair = if (wantHlock) 1f else (camera.zoom ?: 1f)
                val selectedPair = if (stops.size >= 3 && initZoomForPair >= DUAL_PINCH_UP_FACTOR) {
                    1
                } else {
                    0
                }
                val rawZoomRange = info.zoomRange?.let { range ->
                    when {
                        dual && wantDual60 -> android.util.Range(stops.first().first, minOf(range.upper, SINGLE_60_MAX_ZOOM))
                        dual -> range
                        (singleMainPipeline || wantHlg10) && want60 -> {
                            val min60 = if (allowUwIn60) range.lower else 1f
                            android.util.Range(min60, minOf(range.upper, SINGLE_60_MAX_ZOOM))
                        }
                        else -> range
                    }
                }
                baseVideoZoomRange = rawZoomRange
                val hlockActive = wantHlock && (singleMainPipeline || wantBlend30)
                val zoomRange = if (hlockActive) android.util.Range(1f, 1f) else rawZoomRange
                if (hlockActive) currentZoom = 1f
                zoomRange?.let { range -> camera.zoom?.let { camera.setZoom(it.coerceIn(range.lower, range.upper)) } }
                zoomControl.configure(
                    lens = currentLens,
                    zoomRange = zoomRange,
                    currentZoom = camera.zoom,
                    showFocalLengths = mode == Mode.PHOTO,
                ) { lens ->
                    camera.presetZoom(lens, info.zoomRange ?: android.util.Range(1f, 1f))
                }

                val previewSize = if (mode == Mode.VIDEO) info.videoPreviewSize else info.previewSize
                val sensorOrientation = camera.characteristics.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
                val uprightPreview = if (sensorOrientation % 180 == 0) {
                    previewSize
                } else {
                    android.util.Size(previewSize.height, previewSize.width)
                }
                // Use GPU pipeline for dual-lens or on-demand single-stream HDR/HLOCK/Gyro-EIS;
                // native 10-bit HLG10 runs direct Camera2 -> HEVC Main10 for true 10-bit fidelity.
                val usePipeline = mode == Mode.VIDEO && !wantHlg10 && !currentLens.front && !info.vendorVideo &&
                    info.zoomRange != null && (dual || singleMainPipeline || (!liteGpu && profile.gpuVideoPipeline))
                val usePhotoFilterGl = mode == Mode.PHOTO
                // Sensor sizes are landscape; the UI is locked to portrait. The camera rotates its
                // own buffers for the preview, the pipeline draws an upright (portrait) one.
                // Cap live TextureView buffer at 720p during 60fps GPU video (56% less SurfaceFlinger
                // UI composition bandwidth while recorded MP4 keeps full 1080p60 / 2K60 resolution!),
                // and at 540x960 on 2-core mid-range GPUs for 1080p30.
                val bufferSize = when {
                    usePipeline && liteGpu && info.videoFps < CameraController.HIGH_VIDEO_FPS && previewSize.height > 720 ->
                        android.util.Size((previewSize.height / 2).coerceAtLeast(360), (previewSize.width / 2).coerceAtLeast(640))
                    usePipeline && info.videoFps >= CameraController.HIGH_VIDEO_FPS && previewSize.height > 720 -> {
                        val scale = 720f / previewSize.height.toFloat()
                        val w = ((previewSize.height * scale).roundToInt() and 1.inv()).coerceAtLeast(720)
                        val h = ((previewSize.width * scale).roundToInt() and 1.inv()).coerceAtLeast(1280)
                        android.util.Size(w, h)
                    }
                    usePipeline -> android.util.Size(previewSize.height, previewSize.width)
                    usePhotoFilterGl -> uprightPreview
                    else -> previewSize
                }
                val surface = if (wantHlg10) {
                    binding.hdrViewFinder.setAspectRatio(uprightPreview.width, uprightPreview.height)
                    binding.hdrViewFinder.holder.setFixedSize(previewSize.width, previewSize.height)
                    val waiter = if (!hdrSurfaceValid || !binding.hdrViewFinder.holder.surface.isValid) {
                        CompletableDeferred<Surface>().also { hdrSurfaceWaiter = it }
                    } else {
                        null
                    }
                    binding.hdrViewFinder.visibility = View.VISIBLE
                    binding.viewFinder.visibility = View.INVISIBLE
                    previewBufferSize = previewSize
                    if (waiter != null) {
                        withTimeoutOrNull(1500L) { waiter.await() }
                            ?: binding.hdrViewFinder.holder.surface
                    } else {
                        binding.hdrViewFinder.holder.surface
                    }
                } else {
                    binding.hdrViewFinder.visibility = View.GONE
                    binding.viewFinder.visibility = View.VISIBLE
                    binding.viewFinder.setAspectRatio(uprightPreview.width, uprightPreview.height)
                    val texture = binding.viewFinder.surfaceTexture ?: return@launch
                    previewBufferSize = bufferSize
                    texture.setDefaultBufferSize(bufferSize.width, bufferSize.height)
                    Surface(texture).also { previewSurface = it }
                }

                camera.open()
                if (!wantHlg10) {
                    // setAspectRatio's relayout has resized the buffer to the view by now. A size the
                    // HAL doesn't expect gets rounded (here to 4:3), which the vendor camera aborts on.
                    binding.viewFinder.surfaceTexture?.setDefaultBufferSize(bufferSize.width, bufferSize.height)
                }
                if (mode == Mode.VIDEO) {
                    val portraitAspect = uprightPreview.width.toFloat() / uprightPreview.height.coerceAtLeast(1).toFloat()
                    gyroStabilizer.setOpticalIntrinsics(camera.opticalFocalV1x, portraitAspect)
                    triedHlg10 = wantHlg10
                    val recorder = videoRecorder?.takeIf {
                        it.size == info.videoSize && it.fps == info.videoFps && it.hdr10Hlg == wantHlg10
                    } ?: VideoRecorder(applicationContext, info.videoSize, info.videoFps, hdr10Hlg = wantHlg10).also {
                        videoRecorder?.release()
                        videoRecorder = it
                    }
                    recorder.audioProcessor = audioEnhancer::process
                    // Always feed the OpenGL SDR pipeline Xiaomi/MediaTek's native calibrated Rec.709 ISP stream
                    // (feeding 10-bit HLG10 into an 8-bit SurfaceTexture causes harsh contrast & color shifts).
                    val useHlg10Pipeline = false
                if (dual) {
                        dualStops = stops
                        telemetry.targetFps = info.videoFps
                        val scalePriors60 = if (wantDual60) {
                            (0 until stops.size - 1).map { i ->
                                camera.pairOpticalScalePrior(
                                    stops[i].second,
                                    stops[i + 1].second,
                                    stops[i].first,
                                    stops[i + 1].first,
                                )
                            }
                        } else {
                            emptyList()
                        }
                        val baselines60 = if (wantDual60) {
                            (0 until stops.size - 1).map { i ->
                                camera.pairBaselineMeters(stops[i].second, stops[i + 1].second)
                            }
                        } else {
                            emptyList()
                        }
                        val dualStreamSizes = if (wantDual2k60 && info.videoSize.width > CameraController.VIDEO_MAX_WIDTH) {
                            stops.map { (_, physId) ->
                                camera.maxVideoSizeForPhysical(physId, info.videoFps, info.videoSize.width)
                            }
                        } else {
                            emptyList()
                        }
                        val zoomer = DualZoomPipeline(
                            info.videoSize,
                            info.videoSize,
                            sensorOrientation,
                            stops.map { it.first },
                            targetFps = info.videoFps,
                            appContext = applicationContext,
                            cameraTid = camera.cameraThreadTid,
                            telemetry = telemetry,
                            gyroStabilizer = gyroStabilizer,
                            onHdrEvRequest = camera::setHdrAutoEvStops,
                            pairScalePriors = scalePriors60,
                            pairBaselinesM = baselines60,
                            streamSizes = dualStreamSizes,
                        )
                        framePipeline = zoomer
                        // Set OIS=OFF before starting dual session so 400 Hz 3D Quaternion EIS sees 1:1 motion.
                        camera.updateSoftwareGyroEis(
                            active = camera.videoStabilizationEnabled && !hlockActive && gyroStabilizer.isAvailable,
                            resubmit = false,
                        )
                        applyStabilizerMode()
                        zoomer.start(surface, bufferSize)
                        val zoom = if (hlockActive) 1f else (camera.zoom ?: stops[selectedPair].first)
                        zoomer.setDisplayZoom(zoom)
                        zoomer.setHdrNrEnabled(videoHdrEnabled)
                        zoomer.setAiEnhanceEnabled(aiEnhanceEnabled)
                        zoomer.setToneTuning(toneTuning)
                        camera.faceListener = zoomer::onFaceDetected
                        dualPair = selectedPair
                        zoomer.setPair(dualPair) {}
                        camera.startDualVideoSession(dualStreams(zoomer, dualPair))
                    } else if (singleMainPipeline) {
                        telemetry.targetFps = info.videoFps
                        val singleBaseStop = if (currentLens.physicalId == null && currentLens.zoomFactor < 0.95f && (info.zoomRange?.lower ?: 1f) >= 0.99f) {
                            currentLens.zoomFactor
                        } else {
                            1f
                        }
                        val minSingleZoom = rawZoomRange?.lower ?: singleBaseStop
                        val zoomer = DualZoomPipeline(
                            info.videoSize,
                            info.videoSize,
                            sensorOrientation,
                            stops = listOf(singleBaseStop),
                            targetFps = info.videoFps,
                            forceFastTnr = liteGpu,
                            hlg10Input = useHlg10Pipeline,
                            singleHasOis = info.stabilization.optical,
                            minZoom = minSingleZoom,
                            appContext = applicationContext,
                            cameraTid = camera.cameraThreadTid,
                            telemetry = telemetry,
                            gyroStabilizer = gyroStabilizer,
                            onHdrEvRequest = camera::setHdrAutoEvStops,
                        )
                        triedHlg10 = useHlg10Pipeline
                        framePipeline = zoomer
                        camera.updateSoftwareGyroEis(
                            active = (camera.videoStabilizationEnabled || hlockActive) && gyroStabilizer.isAvailable,
                            resubmit = false,
                        )
                        applyStabilizerMode()
                        zoomer.start(surface, bufferSize)
                        zoomer.setDisplayZoom(if (hlockActive) 1f else (camera.zoom ?: 1f))
                        zoomer.setHdrNrEnabled(videoHdrEnabled)
                        zoomer.setAiEnhanceEnabled(aiEnhanceEnabled)
                        zoomer.setToneTuning(toneTuning)
                        camera.faceListener = zoomer::onFaceDetected
                        camera.startPipelineVideoSession(zoomer.surface(0), useHlg10 = useHlg10Pipeline)
                    } else if (usePipeline) {
                        telemetry.targetFps = info.videoFps
                        val blend = LensBlendPipeline(
                            streamSize = info.videoSize,
                            sensorOrientation = sensorOrientation,
                            mainPhysicalId = camera.mainPhysicalId,
                            telemetry = telemetry,
                            gyroStabilizer = gyroStabilizer,
                            onHdrEvRequest = camera::setHdrAutoEvStops,
                        ).also {
                            pipeline = it
                            framePipeline = it
                        }
                        camera.updateSoftwareGyroEis(
                            active = (camera.videoStabilizationEnabled || hlockActive) && gyroStabilizer.isAvailable,
                            resubmit = false,
                        )
                        applyStabilizerMode()
                        blend.start(surface, bufferSize)
                        blend.setHdrNrEnabled(videoHdrEnabled)
                        blend.setAiEnhanceEnabled(aiEnhanceEnabled)
                        blend.setToneTuning(toneTuning)
                        camera.zoom?.let(blend::setDisplayZoom)
                        camera.frameInfoListener = blend::onFrameInfo
                        camera.startPipelineVideoSession(blend.inputSurface)
                    } else {
                        gyroStabilizer.setMode(GyroStabilizer.Mode.OFF)
                        telemetry.targetFps = info.videoFps
                        telemetry.eisTag = when {
                            wantHlg10 && info.stabilization.electronic -> "HW+HLG10"
                            wantHlg10 -> "HLG10"
                            info.stabilization.electronic -> "HW"
                            else -> "OFF"
                        }
                        camera.startVideoSession(surface, recorder.surface, useHlg10 = wantHlg10)
                        if (wantHlg10) {
                            updateModeUi()
                            binding.hdrViewFinder.postDelayed({ hideTransitionCover() }, 120L)
                        }
                    }
                } else {
                    val filterGl = PhotoFilterPipeline(previewSize)
                    photoFilterPipeline = filterGl
                    filterGl.start(surface, bufferSize, photoFilter, photoFilterStrength)
                    camera.startPhotoSession(filterGl.inputSurface)
                }
                awaitingFirstFrame = true
                if (dual) dualRetried = false

                binding.shutterButton.isEnabled = true
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Gagal membuka kamera", e)
                // If an auxiliary hidden back camera ID (e.g. UW ID "2") is blocked by vendor HAL,
                // recover cleanly back onto the primary main camera so the app never gets stuck.
                val mainLens = camera.lenses.firstOrNull { it.key == "main" }
                if (mainLens != null && currentLens.cameraId != mainLens.cameraId && !currentLens.front) {
                    if (mode == Mode.VIDEO && !camera.isNoHwEisCamera(currentLens.cameraId)) {
                        Log.w(TAG, "Auxiliary camera ${currentLens.cameraId} refused HW EIS, retrying with Gyro EIS")
                        camera.markNoHwEisCamera(currentLens.cameraId)
                        restartCamera(RECOVERY_DELAY_MS)
                        return@launch
                    }
                    Log.w(TAG, "Auxiliary camera ${currentLens.cameraId} refused, falling back to main")
                    currentLens = mainLens
                    currentZoom = null
                    getPreferences(MODE_PRIVATE).edit { putString(PREF_LENS, mainLens.key) }
                    restartCamera(RECOVERY_DELAY_MS)
                    return@launch
                }
                // If native 10-bit HLG10 session or HEVC Main10 codec is refused, fall back cleanly to 8-bit GPU HDR.
                if (mode == Mode.VIDEO && (triedHlg10 || camera.hlg10Active)) {
                    camera.hlg10Refused = true
                    Log.w(TAG, "10-bit HLG10 session refused, retrying with 8-bit GPU HDR")
                    restartCamera(RECOVERY_DELAY_MS)
                    return@launch
                }
                // If MediaTek HFPS 60fps vendor session key was refused, fall back cleanly to 30fps.
                if (mode == Mode.VIDEO && camera.hfps60Requested) {
                    camera.hfpsRefused = true
                    Log.w(TAG, "MediaTek HFPS 60fps session refused, retrying at 30fps")
                    restartCamera(RECOVERY_DELAY_MS)
                    return@launch
                }
                // If hardware VHDR/AINR vendor session keys were refused, disable them and retry once
                // with GPU Smart HDR + Temporal NR instead of blaming dual-lens.
                if (mode == Mode.VIDEO && videoHdrEnabled && (camera.hwVhdrRequested || camera.hwAinrRequested)) {
                    camera.hwVideoHdrRefused = true
                    Log.w(TAG, "Hardware VHDR/AINR session refused, retrying with GPU HDR+TNR")
                    restartCamera()
                    return@launch
                }
                // If 2K60 dual physical streams are refused by a vendor HAL, step down cleanly to
                // 1080p60 dual physical streams before ever disabling dual-lens switching!
                if (framePipeline is DualZoomPipeline && dualStops.isNotEmpty() && !horizonLockEnabled &&
                    camera.info.videoFps >= CameraController.HIGH_VIDEO_FPS &&
                    camera.info.videoSize.width > CameraController.VIDEO_MAX_WIDTH && !dual2kRefused
                ) {
                    dual2kRefused = true
                    Log.w(TAG, "Dual-lens 2K60 refused by HAL, falling back cleanly to 1080p60 dual-lens")
                    restartCamera(RECOVERY_DELAY_MS)
                    return@launch
                }
                // If dual physical streams (30p or 60p) are refused by a vendor HAL:
                //  - On known dual-lens MediaTek profiles, rest briefly and retry ONCE before fallback.
                //  - On UNIVERSAL flagships (or after retry), disable dual-physical immediately and
                //    recover seamlessly onto single-stream logical GPU HDR + Gyro EIS.
                if (framePipeline is DualZoomPipeline && dualStops.isNotEmpty() && !horizonLockEnabled) {
                    if (profile.dualZoomVideo && !dualRetried) {
                        dualRetried = true
                        Log.w(TAG, "Dual-lens startup refused, retrying once after HAL rest")
                        showTransitionCover()
                        stopCamera()
                        binding.viewFinder.postDelayed({
                            if (lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)) startCameraIfReady()
                        }, LOGICAL_TO_DUAL_REST_MS)
                        return@launch
                    }
                    dualRefused = true
                    Log.w(TAG, "Dual-lens session refused, falling back to single-stream GPU pipeline")
                    restartCamera(RECOVERY_DELAY_MS)
                    return@launch
                }
                hideTransitionCover()
                Toast.makeText(
                    this@MainActivity,
                    getString(R.string.camera_error, e.message),
                    Toast.LENGTH_LONG,
                ).show()
            }
        }
    }

    private fun applyStabilizerMode() {
        val isGpuVideo = mode == Mode.VIDEO && !currentLens.front &&
            (framePipeline is DualZoomPipeline || framePipeline is LensBlendPipeline)
        if (!isGpuVideo) {
            gyroStabilizer.setMode(GyroStabilizer.Mode.OFF)
            telemetry.eisTag = if (cameraStarted && camera.info.stabilization.electronic) "HW" else "OFF"
            return
        }
        val hlock = profile.horizonLockSupported && horizonLockEnabled && gyroStabilizer.isHorizonLockAvailable
        val eisOn = camera.videoStabilizationEnabled
        when {
            hlock -> {
                // Full 3-axis Swing-Twist Horizon Lock (400 Hz Pitch+Yaw + 360-deg Gravity Roll) with OIS=OFF.
                camera.updateSoftwareGyroEis(true)
                gyroStabilizer.setMode(GyroStabilizer.Mode.HORIZON_LOCK_ONLY)
                telemetry.eisTag = "HLOCK+GYRO"
            }
            eisOn && gyroStabilizer.isAvailable -> {
                camera.updateSoftwareGyroEis(true)
                gyroStabilizer.setMode(GyroStabilizer.Mode.EIS)
                telemetry.eisTag = "GYRO"
            }
            else -> {
                camera.updateSoftwareGyroEis(false)
                gyroStabilizer.setMode(GyroStabilizer.Mode.OFF)
                telemetry.eisTag = "OFF"
            }
        }
    }

    private fun stopCamera() {
        gyroStabilizer.setMode(GyroStabilizer.Mode.OFF)
        if (videoRecorder?.isRecording == true) stopRecording()
        captureJob?.cancel()
        cameraJob?.cancel()
        cameraStarted = false
        binding.shutterButton.isEnabled = false
        camera.close()
        camera.frameInfoListener = null
        camera.faceListener = null
        dualStops = emptyList()
        pairJob?.cancel()
        pairJob = null
        pairWaiters.clear()
        pendingPairSwitch = null
        leadTarget = null
        leadLens = null
        zoomCeiling = null
        framePipeline?.release()
        framePipeline = null
        pipeline = null
        photoFilterPipeline?.release()
        photoFilterPipeline = null
        previewSurface?.release()
        previewSurface = null
    }

    private fun effectiveFocal35mm(): Int? {
        if (currentLens.front) return currentLens.equivalentFocalMm.takeIf { it > 0 }
        val zoom = camera.zoom
        val mainFocal = camera.lenses.firstOrNull { it.key == "main" }?.equivalentFocalMm
            ?: currentLens.equivalentFocalMm
        val mm = if (zoom != null && mainFocal > 0) {
            (mainFocal * zoom).roundToInt()
        } else {
            currentLens.equivalentFocalMm
        }
        return mm.takeIf { it > 0 }
    }

    private fun buildWatermarkMeta(
        style: PhotoWatermark.Style,
        filter: PhotoFilter,
        modeTag: String? = null,
    ): PhotoWatermark.ShotMeta {
        val deviceLabel = if (profile.id != DeviceProfile.Id.UNIVERSAL) {
            profile.displayName
        } else {
            Build.MODEL.ifBlank { "Android" }
        }
        val aperture = runCatching {
            camera.characteristics.get(CameraCharacteristics.LENS_INFO_AVAILABLE_APERTURES)?.firstOrNull()
        }.getOrNull()
        return PhotoWatermark.ShotMeta(
            style = style,
            filter = filter,
            deviceName = deviceLabel,
            focal35mmFallback = effectiveFocal35mm(),
            apertureFallback = aperture,
            modeTag = modeTag,
        )
    }

    private suspend fun finalizePhotoJpeg(
        jpeg: ByteArray,
        exifSourceJpeg: ByteArray,
        filter: PhotoFilter,
        strength: Float,
        watermarkMeta: PhotoWatermark.ShotMeta,
        baseDescription: String? = null,
        needsExifCopyWhenUnmodified: Boolean = false,
        alreadyUpright: Boolean = false,
    ): ByteArray {
        var current = jpeg
        val applyFilter = filter != PhotoFilter.NONE && strength > 0.01f
        val watermarkOn = watermarkMeta.style != PhotoWatermark.Style.NONE
        if (applyFilter) {
            current = PhotoFilterProcessor.apply(
                jpeg = current,
                filter = filter,
                intensity = strength,
                scratchDir = cacheDir,
                exifSourceJpeg = exifSourceJpeg,
                baseDescription = baseDescription,
            )
        }
        if (watermarkOn) {
            val desc = buildString {
                if (!baseDescription.isNullOrBlank()) append(baseDescription)
                if (applyFilter) {
                    if (isNotEmpty()) append(" · ")
                    append("Filter ${filter.description}")
                }
            }.ifBlank { null }
            return PhotoWatermark.apply(
                jpeg = current,
                meta = watermarkMeta,
                scratchDir = cacheDir,
                exifSourceJpeg = exifSourceJpeg,
                baseDescription = desc,
                alreadyUpright = alreadyUpright,
            )
        }
        if (!applyFilter && needsExifCopyWhenUnmodified) {
            return withContext(Dispatchers.IO) {
                ExifCopier.copy(exifSourceJpeg, current, cacheDir, baseDescription ?: "zeMaster")
            }
        }
        return current
    }

    private fun opticalStopsForPhoto(): List<Float> {
        if (currentLens.front) return emptyList()
        return camera.lenses
            .filter { !it.front && it.cameraId == currentLens.cameraId }
            .map { it.zoomFactor }
            .distinct()
            .sorted()
    }

    private fun takePhoto() {
        binding.shutterButton.isEnabled = false
        flashViewfinder()
        val activeFilter = photoFilter
        val activeStrength = photoFilterStrength
        val wmMeta = buildWatermarkMeta(watermarkStyle, activeFilter)
        val runAi = aiEnhanceEnabled
        val shotZoom = camera.zoom
        val shotStops = opticalStopsForPhoto()
        val shotFront = currentLens.front
        captureJob = lifecycleScope.launch {
            var showedAiStatus = false
            try {
                val withRaw = rawEnabled && camera.info.rawSize != null
                val output = camera.capture(deviceOrientation, withRaw)
                val baseName = ImageSaver.newBaseName()
                var aiResult: NpuPhotoEnhancer.Result? = null
                val savedUri = try {
                    val enhancedJpeg = if (runAi) {
                        val shotIso = output.result.get(CaptureResult.SENSOR_SENSITIVITY)
                        val estCrop = NpuPhotoEnhancer.computeDigitalCrop(shotZoom, shotStops, shotFront)
                        if (estCrop >= 1.22f || (shotIso ?: 0) >= 800) {
                            showStatus(R.string.ai_processing)
                            showedAiStatus = true
                        }
                        NpuPhotoEnhancer.enhance(
                            context = applicationContext,
                            jpeg = output.jpeg,
                            exifSourceJpeg = output.jpeg,
                            zoomRatio = shotZoom,
                            opticalStops = shotStops,
                            isoHint = shotIso,
                            isFrontCamera = shotFront,
                            scratchDir = cacheDir,
                        ).also { aiResult = it }.jpeg
                    } else {
                        output.jpeg
                    }
                    val aiDesc = aiResult?.let {
                        if (it.usedNpu && it.digitalCropFactor >= 1.22f) {
                            "AI Zoom %.1fx (%s)".format(it.digitalCropFactor, it.accelerator)
                        } else if (it.usedNpu) {
                            "AI NPU (%s)".format(it.accelerator)
                        } else {
                            "AI Enhance"
                        }
                    }
                    val jpegToSave = finalizePhotoJpeg(
                        jpeg = enhancedJpeg,
                        exifSourceJpeg = output.jpeg,
                        filter = activeFilter,
                        strength = activeStrength,
                        watermarkMeta = wmMeta,
                        baseDescription = aiDesc,
                    )
                    saver.saveJpeg(jpegToSave, baseName)
                } catch (e: Throwable) {
                    output.raw?.close()
                    throw e
                }
                output.raw?.let {
                    saver.saveDng(it, output.result, camera.characteristics, output.orientationDegrees, baseName)
                }
                onMediaSaved(savedUri, "image/jpeg")
                val ai = aiResult
                if (output.raw == null && ai != null && ai.usedNpu && ai.digitalCropFactor >= 1.22f) {
                    Toast.makeText(
                        this@MainActivity,
                        getString(R.string.photo_saved_ai_zoom, ai.digitalCropFactor, ai.elapsedMs / 1000f),
                        Toast.LENGTH_SHORT,
                    ).show()
                } else {
                    val message = if (output.raw != null) R.string.photo_saved_raw else R.string.photo_saved
                    Toast.makeText(this@MainActivity, message, Toast.LENGTH_SHORT).show()
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Capture gagal", e)
                Toast.makeText(
                    this@MainActivity,
                    getString(R.string.photo_failed, e.message),
                    Toast.LENGTH_LONG,
                ).show()
            } finally {
                if (showedAiStatus && pendingHdrMerges == 0) binding.statusText.visibility = View.GONE
                binding.shutterButton.isEnabled = cameraStarted
            }
        }
    }

    private fun takeHdrPhoto(look: HdrMerger.Look) {
        if (pendingHdrMerges >= MAX_PENDING_HDR_MERGES) return
        binding.shutterButton.isEnabled = false
        setModeSwitchEnabled(false)
        flashViewfinder()
        showStatus(R.string.hdr_capturing)
        val activeFilter = photoFilter
        val activeStrength = photoFilterStrength
        val wmTag = if (look == HdrMerger.Look.BRIGHT) "HDR+" else "HDR"
        val wmMeta = buildWatermarkMeta(watermarkStyle, activeFilter, modeTag = wmTag)
        val runAi = aiEnhanceEnabled
        val shotZoom = camera.zoom
        val shotStops = opticalStopsForPhoto()
        val shotFront = currentLens.front
        captureJob = lifecycleScope.launch {
            val frames: List<ByteArray>
            try {
                // Cap shutter at 1/30 s so moving subjects stay crisp across the bracket frames.
                frames = camera.captureBracket(
                    deviceOrientation,
                    look.evSteps,
                    maxShutterNs = HDR_MAX_SHUTTER_NS,
                )
            } catch (e: CancellationException) {
                if (pendingHdrMerges == 0) binding.statusText.visibility = View.GONE
                binding.shutterButton.isEnabled = cameraStarted
                setModeSwitchEnabled(true)
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "HDR gagal", e)
                Toast.makeText(
                    this@MainActivity,
                    getString(R.string.photo_failed, e.message),
                    Toast.LENGTH_LONG,
                ).show()
                if (pendingHdrMerges == 0) binding.statusText.visibility = View.GONE
                binding.shutterButton.isEnabled = cameraStarted
                setModeSwitchEnabled(true)
                return@launch
            }

            // Camera hardware is free right after the ~150 ms bracket finishes: unlock shutter
            // immediately and complete the fast multi-res Mertens merge asynchronously.
            val baseName = ImageSaver.newBaseName()
            val reference = look.evSteps.indexOf(0f)
            pendingHdrMerges++
            showStatus(R.string.hdr_processing)
            binding.shutterButton.isEnabled = cameraStarted && pendingHdrMerges < MAX_PENDING_HDR_MERGES
            setModeSwitchEnabled(true)

            lifecycleScope.launch {
                try {
                    val start = SystemClock.elapsedRealtime()
                    val merged = HdrMerger.merge(frames, reference, look)
                    val description = "HDR ${look.name.lowercase()}, EV " + look.evSteps.joinToString("/") { "%+.0f".format(it) }
                    val enhanced = if (runAi) {
                        NpuPhotoEnhancer.enhance(
                            context = applicationContext,
                            jpeg = merged,
                            exifSourceJpeg = frames[reference],
                            zoomRatio = shotZoom,
                            opticalStops = shotStops,
                            isFrontCamera = shotFront,
                            alreadyUpright = true,
                            scratchDir = cacheDir,
                            baseDescription = description,
                        ).jpeg
                    } else {
                        merged
                    }
                    val withExif = finalizePhotoJpeg(
                        jpeg = enhanced,
                        exifSourceJpeg = frames[reference],
                        filter = activeFilter,
                        strength = activeStrength,
                        watermarkMeta = wmMeta,
                        baseDescription = description,
                        needsExifCopyWhenUnmodified = !runAi,
                        alreadyUpright = true,
                    )
                    val hdrUri = saver.saveJpeg(withExif, baseName + "_HDR")
                    onMediaSaved(hdrUri, "image/jpeg")
                    val seconds = (SystemClock.elapsedRealtime() - start) / 1000f
                    Toast.makeText(this@MainActivity, getString(R.string.hdr_saved, seconds), Toast.LENGTH_SHORT).show()
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    Log.e(TAG, "HDR gagal", e)
                    Toast.makeText(
                        this@MainActivity,
                        getString(R.string.photo_failed, e.message),
                        Toast.LENGTH_LONG,
                    ).show()
                } finally {
                    pendingHdrMerges = (pendingHdrMerges - 1).coerceAtLeast(0)
                    if (pendingHdrMerges == 0) binding.statusText.visibility = View.GONE
                    binding.shutterButton.isEnabled = cameraStarted
                }
            }
        }
    }

    private fun takeMultiFrameNrPhoto() {
        binding.shutterButton.isEnabled = false
        setModeSwitchEnabled(false)
        flashViewfinder()
        showStatus(R.string.mfnr_capturing)
        val activeFilter = photoFilter
        val activeStrength = photoFilterStrength
        val wmMeta = buildWatermarkMeta(watermarkStyle, activeFilter, modeTag = "MFNR")
        val runAi = aiEnhanceEnabled
        val shotZoom = camera.zoom
        val shotStops = opticalStopsForPhoto()
        val shotFront = currentLens.front
        captureJob = lifecycleScope.launch {
            try {
                // The ISP's own noise reduction and sharpening are off: they smear the fine detail
                // that averaging keeps, and averaging removes the noise they would have removed.
                val frames = camera.captureBracket(
                    deviceOrientation,
                    evSteps = List(MFNR_FRAMES) { 0f },
                    maxShutterNs = MFNR_MAX_SHUTTER_NS,
                    ispProcessingOff = true,
                    jpegQuality = 100,
                )
                val reference = MFNR_FRAMES / 2

                showStatus(R.string.mfnr_processing)
                val start = SystemClock.elapsedRealtime()
                val result = MultiFrameDenoise.merge(frames, reference)
                val description = "Multi-frame noise reduction, ${result.framesUsed}/$MFNR_FRAMES frames"
                val enhanced = if (runAi) {
                    NpuPhotoEnhancer.enhance(
                        context = applicationContext,
                        jpeg = result.jpeg,
                        exifSourceJpeg = frames[reference],
                        zoomRatio = shotZoom,
                        opticalStops = shotStops,
                        isFrontCamera = shotFront,
                        isMfnr = true,
                        alreadyUpright = true,
                        scratchDir = cacheDir,
                        baseDescription = description,
                    ).jpeg
                } else {
                    result.jpeg
                }
                val withExif = finalizePhotoJpeg(
                    jpeg = enhanced,
                    exifSourceJpeg = frames[reference],
                    filter = activeFilter,
                    strength = activeStrength,
                    watermarkMeta = wmMeta,
                    baseDescription = description,
                    needsExifCopyWhenUnmodified = !runAi,
                    alreadyUpright = true,
                )
                val mfnrUri = saver.saveJpeg(withExif, ImageSaver.newBaseName() + "_MFNR")
                onMediaSaved(mfnrUri, "image/jpeg")
                val seconds = (SystemClock.elapsedRealtime() - start) / 1000f
                Toast.makeText(
                    this@MainActivity,
                    getString(R.string.mfnr_saved, result.noiseReductionPercent, result.framesUsed, seconds),
                    Toast.LENGTH_LONG,
                ).show()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "MFNR gagal", e)
                Toast.makeText(
                    this@MainActivity,
                    getString(R.string.photo_failed, e.message),
                    Toast.LENGTH_LONG,
                ).show()
            } finally {
                binding.statusText.visibility = View.GONE
                binding.shutterButton.isEnabled = cameraStarted
                setModeSwitchEnabled(true)
            }
        }
    }

    private fun showStatus(textRes: Int) {
        binding.statusText.setText(textRes)
        binding.statusText.visibility = View.VISIBLE
    }

    private fun toggleRecording() {
        val recorder = videoRecorder ?: return
        if (recorder.isRecording) {
            stopRecording()
            return
        }
        try {
            audioEnhancer.resetState()
            audioEnhancer.setTuning(audioTuning)
            recorder.audioProcessor = audioEnhancer::process
            recorder.start(
                orientationHint = camera.captureOrientation(deviceOrientation),
                withAudio = isGranted(Manifest.permission.RECORD_AUDIO),
            )
            val baseName = recorder.lastBaseName ?: "ZEM_${System.currentTimeMillis()}"
            telemetry.startCsv(getExternalFilesDir(null) ?: filesDir, baseName)
            val gpu = framePipeline
            if (gpu != null) gpu.startEncoding(recorder.surface) else camera.setRecording(true)
        } catch (e: Exception) {
            telemetry.stopCsv()
            Log.e(TAG, "Gagal mulai merekam", e)
            Toast.makeText(this, getString(R.string.video_failed, e.message), Toast.LENGTH_LONG).show()
            return
        }
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        binding.shutterButton.isActivated = true
        setModeSwitchEnabled(false)
        startTimer()
    }

    private fun stopRecording() {
        val recorder = videoRecorder ?: return
        val gpu = framePipeline
        if (gpu != null) gpu.stopEncoding() else camera.setRecording(false)
        telemetry.stopCsv()
        val uri = try {
            recorder.stop()
        } catch (e: Exception) {
            Log.e(TAG, "Gagal menyimpan video", e)
            null
        }
        window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        timerJob?.cancel()
        binding.recordTime.visibility = View.GONE
        binding.shutterButton.isActivated = false
        setModeSwitchEnabled(true)
        if (uri != null) onMediaSaved(uri, "video/mp4")
        Toast.makeText(
            this,
            if (uri != null) R.string.video_saved else R.string.video_empty,
            Toast.LENGTH_SHORT,
        ).show()
    }

    private fun startTimer() {
        val start = SystemClock.elapsedRealtime()
        binding.recordTime.visibility = View.VISIBLE
        timerJob = lifecycleScope.launch {
            var lastSec = -1L
            while (isActive) {
                val seconds = (SystemClock.elapsedRealtime() - start) / 1000
                if (seconds != lastSec) {
                    lastSec = seconds
                    binding.recordTime.text = getString(R.string.record_time, seconds / 60, seconds % 60)
                }
                delay(250)
            }
        }
    }

    private fun onTapToFocus(x: Float, y: Float, viewW: Int, viewH: Int) {
        if (!cameraStarted || viewW <= 0 || viewH <= 0) return
        binding.focusRing.showAt(x, y)
        camera.tapToFocus(x / viewW.toFloat(), y / viewH.toFloat())
    }

    private fun flashViewfinder() {
        binding.viewFinder.animate().cancel()
        binding.viewFinder.alpha = 0.2f
        binding.viewFinder.animate().alpha(1f).setDuration(150).start()
    }

    private companion object {
        const val TAG = "zeMaster"
        const val PREF_RAW = "raw_enabled"
        const val PREF_LENS = "lens"
        const val PREF_PROCESSING = "processing"
        const val PREF_DUAL_PAIR = "dual_pair"
        const val PREF_VIDEO_HDR = "video_hdr"
        const val PREF_EIS = "video_eis"
        const val PREF_HLOCK = "video_hlock"
        const val PREF_AI_ENHANCE = "ai_enhance"
        const val PREF_GRID = "grid_mode"
        const val PREF_PHOTO_FILTER = "photo_filter"
        const val PREF_PHOTO_FILTER_STRENGTH = "photo_filter_strength"
        const val PREF_WATERMARK = "photo_watermark"
        const val PREF_WATERMARK_STYLE = "photo_watermark_style"
        const val PREF_NR_MODE = "nr_mode"
        const val PREF_EDGE_MODE = "edge_mode"
        const val PREF_HW_CAP_VERSION = "hw_cap_version"
        const val CURRENT_HW_CAP_VERSION = 2
        const val VIDEO_MODE_UW_MAIN = 0
        const val VIDEO_MODE_MAIN_TELE = 1
        const val VIDEO_MODE_MAIN_60 = 2
        const val SINGLE_60_MAX_ZOOM = 4f
        const val SINGLE_60_UW_WAKE_ZOOM = 0.985f
        const val SINGLE_60_UW_WAKE_TIMEOUT_MS = 260L
        const val MFNR_FRAMES = 6
        // Keeps each handheld frame sharp; brighter scenes simply use their metered shutter.
        const val MFNR_MAX_SHUTTER_NS = 33_333_333L
        const val HDR_MAX_SHUTTER_NS = 33_333_333L
        const val MAX_PENDING_HDR_MERGES = 2
        // Upper digital zoom limit for the 0.6-1x pair (keeps 5x preset outside this pair).
        const val DUAL_PAIR0_MAX_ZOOM = 3f
        // Measured: a lens takes ~0.6 s to start after it is asked for.
        const val LENS_PREPARE_TIMEOUT_MS = 1000L
        // Measured: the tele delivers ~430 ms after the lead asks for it; landing a little later
        // keeps the soft, digitally zoomed still short.
        const val LEAD_MIN_ANIMATION_MS = 600L
        const val WAYPOINT_MARGIN = 1.03f
        // Dual-lens video (prototype): from this zoom up.
        const val DUAL_ZOOM_ENABLED = true
        const val DUAL_MIN_ZOOM = 0.99f
        // A zoom this close to a lens's stop counts as that stop when picking the lens pair.
        const val PAIR_TOLERANCE = 0.99f
        const val DUAL_BOUNDARY_TOLERANCE = 1.12f
        // 0.6x -> 5x: swap 0.6x out for 5x right after entering 1x (~1.08x).
        const val DUAL_IN_SWITCH_FACTOR = 1.08f
        // Pair 0 (0.6x + 1x) covers 0.6x..2.05x directly on the live 1x Main sensor; manual
        // pinch/dial above 2.15x while in Pair 0 automatically activates Pair 1 (1x + 5x).
        const val DUAL_PAIR0_COVER_MAX = 2.05f
        const val DUAL_PINCH_UP_FACTOR = 2.15f
        // 5x -> 0.6x: swap 5x out for 0.6x right after Tele fades out onto 1x (~4.25x).
        const val DUAL_OUT_SWITCH_FACTOR = 0.85f
        const val DUAL_IN_PAIR_SWITCH_MIN_MS = 950L
        const val DUAL_CROSS_PAIR_MIN_MS = 1250L
        const val PAIR_LIVE_TIMEOUT_MS = 1500L
        const val PHOTO_TO_VIDEO_REST_MS = 380L
        const val LOGICAL_TO_DUAL_REST_MS = 500L
        // A zoom-out prepares the wider lens only when starting within this factor of the lens's own zoom.
        const val PREPARE_FROM_MAX_FACTOR = 1.05f
        const val LENS_SWITCH_TOLERANCE = 0.97f
        const val RECOVERY_COOLDOWN_MS = 10_000L
        // The camera service needs a moment after a HAL restart before it accepts opens again.
        const val RECOVERY_DELAY_MS = 1_500L
        const val COVER_BLUR_PX = 24f
        const val COVER_FADE_MS = 220L
    }
}
