package com.zeez.zecam

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Outline
import android.graphics.RenderEffect
import android.graphics.Shader
import android.hardware.camera2.CameraCharacteristics
import android.graphics.SurfaceTexture
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.SystemClock
import android.provider.MediaStore
import android.util.Log
import android.view.OrientationEventListener
import android.view.Surface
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
import com.zeez.zecam.camera.CameraController
import com.zeez.zecam.camera.CameraController.Mode
import com.zeez.zecam.camera.DeviceProfile
import com.zeez.zecam.camera.ImageSaver
import com.zeez.zecam.camera.Lens
import com.zeez.zecam.camera.VideoRecorder
import com.zeez.zecam.camera.VideoTelemetry
import com.zeez.zecam.gl.DualZoomPipeline
import com.zeez.zecam.gl.FramePipeline
import com.zeez.zecam.gl.GyroStabilizer
import com.zeez.zecam.gl.LensBlendPipeline
import com.zeez.zecam.databinding.ActivityMainBinding
import com.zeez.zecam.hdr.ExifCopier
import com.zeez.zecam.hdr.HdrMerger
import com.zeez.zecam.hdr.MultiFrameDenoise
import com.zeez.zecam.ui.GridOverlayView
import com.zeez.zecam.ui.ManualControlsPanel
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
    private lateinit var zoomControl: ZoomControl

    private val profile = DeviceProfile.current
    private var mode = Mode.PHOTO
    private var cameraStarted = false
    private var cameraJob: Job? = null
    private var captureJob: Job? = null
    private var timerJob: Job? = null
    private var previewSurface: Surface? = null
    private var videoRecorder: VideoRecorder? = null
    private val telemetry = VideoTelemetry()
    private lateinit var gyroStabilizer: GyroStabilizer
    private var deviceOrientation = OrientationEventListener.ORIENTATION_UNKNOWN
    private var rawEnabled = true
    // 0 = 0.6-1x dual 30fps, 1 = 1-5x dual 30fps, 2 = 1x HDR 60fps (single-lens + HW EIS/VHDR)
    private var preferredDualPair = 0
    private var videoHdrEnabled = false
    private var horizonLockEnabled = false
    private var baseVideoZoomRange: android.util.Range<Float>? = null
    private var awaitingFirstFrame = false
    private var previewBufferSize: android.util.Size? = null
    // GPU path of the current video session (any kind), and the single-camera one when that's it.
    private var framePipeline: FramePipeline? = null
    private var pipeline: LensBlendPipeline? = null
    // The HAL refused the dual-lens session this run; retry once after a brief HAL rest first.
    private var dualRefused = false
    private var dualRetried = false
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
        controlsPanel = ManualControlsPanel(binding) { camera.applySettings(it) }
        camera.deviceLostListener = ::onCameraLost
        camera.liveListener = { values ->
            controlsPanel.onLiveValues(values)
        }

        // Keep composition grid aligned 1:1 with the viewfinder's exact captured aspect ratio.
        binding.viewFinder.addOnLayoutChangeListener { v, _, _, _, _, _, _, _, _ ->
            if (v.width > 0 && v.height > 0 &&
                (binding.gridOverlay.layoutParams.width != v.width || binding.gridOverlay.layoutParams.height != v.height)
            ) {
                binding.gridOverlay.updateLayoutParams {
                    width = v.width
                    height = v.height
                }
            }
        }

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

        val prefs = getPreferences(MODE_PRIVATE)
        rawEnabled = prefs.getBoolean(PREF_RAW, profile.defaultRawEnabled)
        processing = Processing.entries.getOrNull(prefs.getInt(PREF_PROCESSING, 0)) ?: Processing.NONE
        preferredDualPair = prefs.getInt(PREF_DUAL_PAIR, 0).coerceIn(0, VIDEO_MODE_MAIN_60)
        videoHdrEnabled = prefs.getBoolean(PREF_VIDEO_HDR, false)
        horizonLockEnabled = prefs.getBoolean(PREF_HLOCK, false)
        gridMode = GridOverlayView.Mode.entries.getOrNull(prefs.getInt(PREF_GRID, 0)) ?: GridOverlayView.Mode.OFF
        binding.gridOverlay.mode = gridMode
        camera.videoHdrEnabled = videoHdrEnabled
        camera.videoStabilizationEnabled = prefs.getBoolean(PREF_EIS, true)

        binding.rawToggle.setOnClickListener {
            changeCameraSetting {
                rawEnabled = !rawEnabled
                prefs.edit { putBoolean(PREF_RAW, rawEnabled) }
            }
            if (lensMode()) Toast.makeText(this, R.string.raw_zoom_off, Toast.LENGTH_SHORT).show()
        }
        binding.gridToggle.setOnClickListener {
            gridMode = GridOverlayView.Mode.entries[(gridMode.ordinal + 1) % GridOverlayView.Mode.entries.size]
            binding.gridOverlay.mode = gridMode
            prefs.edit { putInt(PREF_GRID, gridMode.ordinal) }
            updateModeUi()
        }
        binding.hdrToggle.setOnClickListener {
            if (mode == Mode.VIDEO) {
                videoHdrEnabled = !videoHdrEnabled
                camera.videoHdrEnabled = videoHdrEnabled
                prefs.edit { putBoolean(PREF_VIDEO_HDR, videoHdrEnabled) }
                (framePipeline as? DualZoomPipeline)?.setHdrNrEnabled(videoHdrEnabled)
                updateModeUi()
            } else {
                changeCameraSetting {
                    processing = Processing.entries[(processing.ordinal + 1) % Processing.entries.size]
                    prefs.edit { putInt(PREF_PROCESSING, processing.ordinal) }
                }
            }
        }
        binding.fpsToggle.setOnClickListener {
            if (isBusy()) return@setOnClickListener
            preferredDualPair = (preferredDualPair + 1) % 3
            prefs.edit { putInt(PREF_DUAL_PAIR, preferredDualPair) }
            // Switching into the dedicated 60fps mode enables HDR 60fps automatically.
            if (preferredDualPair == VIDEO_MODE_MAIN_60 && !videoHdrEnabled) {
                videoHdrEnabled = true
                camera.videoHdrEnabled = true
                prefs.edit { putBoolean(PREF_VIDEO_HDR, true) }
            }
            // Start cleanly at 1x when switching between 0.6-1x, 1-5x, and 1x 60fps.
            currentZoom = 1f
            updateModeUi()
            // MediaTek HAL needs a brief rest after closing Device 0 before reconfiguring streams.
            val restMs = if (preferredDualPair != VIDEO_MODE_MAIN_60) PHOTO_TO_VIDEO_REST_MS else 250L
            restartCamera(restMs)
        }
        binding.eisToggle.setOnClickListener {
            if (isBusy()) return@setOnClickListener
            val dualGyroMode = mode == Mode.VIDEO && !currentLens.front &&
                preferredDualPair != VIDEO_MODE_MAIN_60 && !horizonLockEnabled &&
                framePipeline is DualZoomPipeline
            if (dualGyroMode) {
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
                Toast.makeText(this, R.string.hlock_on_toast, Toast.LENGTH_SHORT).show()
            }
            updateModeUi()
            if (cameraStarted && mode == Mode.VIDEO && !currentLens.front) {
                if (preferredDualPair == VIDEO_MODE_MAIN_60 && framePipeline is DualZoomPipeline) {
                    // HDR 60p is already on single-stream Hardware EIS: toggle Horizon Lock instantly.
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
                    // Dual-lens modes switch to single-stream 1x Hardware EIS for zero-jelly Horizon Lock.
                    val restMs = if (horizonLockEnabled) 250L else PHOTO_TO_VIDEO_REST_MS
                    restartCamera(restMs)
                }
            }
        }

        val savedLens = prefs.getString(PREF_LENS, null)
        currentLens = camera.lenses.firstOrNull { it.key == savedLens } ?: camera.lenses.first()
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
        )

        updateModeUi()
        if (!hasPermissions()) permissionLauncher.launch(requiredPermissions)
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

    private fun hasPermissions() = requiredPermissions.all(::isGranted)

    private fun isGranted(permission: String) =
        ContextCompat.checkSelfPermission(this, permission) == PackageManager.PERMISSION_GRANTED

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
        pendingPairSwitch?.let { pending ->
            val reached = if (pending.zoomingIn) zoom >= pending.triggerZoom else zoom <= pending.triggerZoom
            if (reached) {
                pendingPairSwitch = null
                usePair(pending.targetPair) {}
            }
        }
        framePipeline?.setDisplayZoom(zoom)
        // During a lead the camera is already at the target; only the picture animates. After
        // preparing a wider lens, don't let the animation's first steps send it back.
        if (leadTarget == null) camera.setZoom(zoomCeiling?.let { minOf(zoom, it) } ?: zoom)
    }

    /**
     * Before a preset animation. The HAL only starts a lens switch once the zoom reaches that
     * lens (1x, 5x) and then takes 0.2-0.4 s, so the new lens used to arrive after the animation.
     */
    private fun prepareZoom(from: Float, to: Float, start: (minDurationMs: Long) -> Unit) {
        // Dual-lens video is locked to the user's chosen pair (0.6-1x or 1-5x), so both lenses
        // are already live and zooming never pauses or switches pairs.
        if (framePipeline is DualZoomPipeline) {
            start(0L)
            return
        }
        val blend = pipeline
        if (blend != null && to > from && crossesLensSwitch(from, to)) {
            // Zooming in onto another lens: send the camera straight to the target so the switch
            // runs during the animation; the pipeline draws the animation from the frames meanwhile.
            // Long enough that the new lens (up to ~0.8 s to start) is usually there on arrival.
            leadTarget = to
            leadLens = lensStops().lastOrNull { (stop, _) -> to >= stop * LENS_SWITCH_TOLERANCE }?.second
            blend.beginLead()
            camera.setZoom(to)
            start(LEAD_MIN_ANIMATION_MS)
            return
        }
        // Zooming out from a lens (5x tele, 1x main) to the wider one: have the HAL bring that one
        // up first, so its start-up stall happens before the animation instead of in the middle.
        val stops = lensStops()
        val current = stops.indexOfLast { from >= it.first * LENS_SWITCH_TOLERANCE }
        if (to < from && current > 0 && camera.zoom != null) {
            val (stop, _) = stops[current]
            // Only from (about) that lens's own zoom: from further in, the jump to it would show.
            if (from <= stop * PREPARE_FROM_MAX_FACTOR && to < stop * LENS_SWITCH_TOLERANCE) {
                val prepareZoom = stop * CameraController.PREPARE_ZOOM_FACTOR
                zoomCeiling = prepareZoom
                camera.prepareLens(stops[current - 1].second, prepareZoom, LENS_PREPARE_TIMEOUT_MS) { start(0L) }
                return
            }
        }
        start(0L)
    }

    /**
     * Video: a preset animation across two lens switches (0.6x <-> 5x) stops at the lens between
     * (1x), so each switch is a single neighbour step the HAL handles quickly, and a zoom-in onto
     * the tele starts from a main-lens frame instead of an ultra-wide one zoomed 8x.
     */
    private fun zoomWaypoint(from: Float, to: Float): Float? {
        // DualZoomPipeline glides straight across 1x in one continuous curve; only the single-camera
        // fallback needs a waypoint between two HAL lens switches.
        val stops = if (pipeline != null) lensStops() else return null
        val between = stops.map { it.first }
            .filter { it > minOf(from, to) * WAYPOINT_MARGIN && it < maxOf(from, to) / WAYPOINT_MARGIN }
        return if (to > from) between.firstOrNull() else between.lastOrNull()
    }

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
        return (dualPair == 0 || low >= dualStops[dualPair].first * PAIR_TOLERANCE) &&
            (dualPair == last || high <= dualStops[dualPair + 1].first / PAIR_TOLERANCE)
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
        updateModeUi()
        // MediaTek dual-physical-stream devices (e.g. Xiaomi 15T Pro) need a brief rest after
        // closing a logical photo session; lightweight direct-video devices switch immediately.
        if (profile.dualZoomVideo && mode == Mode.VIDEO && cameraStarted && !currentLens.front) {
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
        binding.gridToggle.setText(gridMode.labelRes)
        binding.gridToggle.isSelected = gridMode != GridOverlayView.Mode.OFF
        binding.hdrToggle.visibility = if (!video || (!currentLens.front && profile.gpuVideoPipeline)) View.VISIBLE else View.GONE
        binding.hdrToggle.isSelected = if (video) videoHdrEnabled else processing != Processing.NONE
        binding.hdrToggle.setText(if (video) R.string.hdr else processing.label)

        binding.fpsToggle.visibility =
            if (video && !currentLens.front && (profile.dualZoomVideo || profile.video60HdrMode)) View.VISIBLE else View.GONE
        binding.fpsToggle.setText(
            when (preferredDualPair) {
                VIDEO_MODE_UW_MAIN -> R.string.pair_uw_main
                VIDEO_MODE_MAIN_TELE -> R.string.pair_main_tele
                else -> if (videoHdrEnabled) R.string.video_60_hdr else R.string.video_60_sdr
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
    }

    private fun startCameraIfReady() {
        if (cameraStarted || !hasPermissions() || !binding.viewFinder.isAvailable) return
        cameraStarted = true

        cameraJob = lifecycleScope.launch {
            try {
                val want60 = profile.video60HdrMode && mode == Mode.VIDEO && !currentLens.front &&
                    preferredDualPair == VIDEO_MODE_MAIN_60
                val wantHlock = profile.horizonLockSupported && mode == Mode.VIDEO && !currentLens.front &&
                    horizonLockEnabled && gyroStabilizer.isHorizonLockAvailable
                val wantSingleMain = want60 || wantHlock
                val reqFps = if (want60) CameraController.HIGH_VIDEO_FPS else CameraController.DEFAULT_VIDEO_FPS
                val info = camera.select(
                    currentLens,
                    lensMode(),
                    mode == Mode.VIDEO,
                    reqFps,
                    if (wantHlock) 1f else currentZoom,
                    allowVendorVideo = !want60,
                    preferPreviewEis = wantSingleMain,
                )
                updateModeUi()
                controlsPanel.bind(camera.capabilities)
                // Video can't expose longer than one frame.
                controlsPanel.setMaxExposure(if (mode == Mode.VIDEO) 1_000_000_000L / info.videoFps else null)
                camera.applySettings(controlsPanel.settings)

                // Back-camera video modes:
                //  - Flagship profile (Xiaomi 15T Pro): dual physical streams @ 1080p30 + HDR 60p + 1x HLOCK
                //  - Lightweight profile (Redmi Note 14 Pro 5G / Universal): direct Camera2 + Hardware OIS/EIS
                val stops = if (info.zoomRange != null) lensStops() else emptyList()
                val dual = profile.dualZoomVideo && DUAL_ZOOM_ENABLED && !dualRefused && mode == Mode.VIDEO &&
                    !currentLens.front && !wantSingleMain && !info.vendorVideo &&
                    info.videoFps == CameraController.DEFAULT_VIDEO_FPS && stops.size >= 2
                val singleMainPipeline = profile.gpuVideoPipeline && wantSingleMain && mode == Mode.VIDEO &&
                    !currentLens.front && info.zoomRange != null
                val selectedPair = preferredDualPair.coerceIn(0, (stops.size - 2).coerceAtLeast(0))
                val rawZoomRange = info.zoomRange?.let { range ->
                    when {
                        dual -> {
                            val low = stops[selectedPair].first
                            val high = if (selectedPair == 0) {
                                minOf(range.upper, DUAL_PAIR0_MAX_ZOOM)
                            } else {
                                range.upper
                            }
                            android.util.Range(low, maxOf(low, high))
                        }
                        singleMainPipeline -> {
                            android.util.Range(1f, minOf(range.upper, SINGLE_60_MAX_ZOOM))
                        }
                        else -> range
                    }
                }
                baseVideoZoomRange = rawZoomRange
                val hlockActive = wantHlock && singleMainPipeline
                val zoomRange = if (hlockActive) android.util.Range(1f, 1f) else rawZoomRange
                if (hlockActive) currentZoom = 1f
                zoomRange?.let { range -> camera.zoom?.let { camera.setZoom(it.coerceIn(range.lower, range.upper)) } }
                zoomControl.configure(currentLens, zoomRange, camera.zoom) { lens ->
                    camera.presetZoom(lens, info.zoomRange ?: android.util.Range(1f, 1f))
                }

                val previewSize = if (mode == Mode.VIDEO) info.videoPreviewSize else info.previewSize
                // Flagship profile routes back video through GPU; lightweight profile goes direct to TextureView + MediaRecorder.
                val usePipeline = profile.gpuVideoPipeline && mode == Mode.VIDEO && !currentLens.front &&
                    !info.vendorVideo && info.zoomRange != null
                // Sensor sizes are landscape; the UI is locked to portrait. The camera rotates its
                // own buffers for the preview, the pipeline draws an upright (portrait) one.
                val bufferSize = if (usePipeline) android.util.Size(previewSize.height, previewSize.width) else previewSize
                binding.viewFinder.setAspectRatio(previewSize.height, previewSize.width)
                val texture = binding.viewFinder.surfaceTexture ?: return@launch
                previewBufferSize = bufferSize
                texture.setDefaultBufferSize(bufferSize.width, bufferSize.height)
                val surface = Surface(texture).also { previewSurface = it }

                camera.open()
                // setAspectRatio's relayout has resized the buffer to the view by now. A size the
                // HAL doesn't expect gets rounded (here to 4:3), which the vendor camera aborts on.
                texture.setDefaultBufferSize(bufferSize.width, bufferSize.height)
                if (mode == Mode.VIDEO) {
                    val recorder = videoRecorder?.takeIf { it.size == info.videoSize && it.fps == info.videoFps }
                        ?: VideoRecorder(applicationContext, info.videoSize, info.videoFps).also {
                            videoRecorder?.release()
                            videoRecorder = it
                        }
                    val sensorOrientation = camera.characteristics.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
                    if (dual) {
                        dualStops = stops
                        telemetry.targetFps = info.videoFps
                        val zoomer = DualZoomPipeline(
                            info.videoSize,
                            info.videoSize,
                            sensorOrientation,
                            stops.map { it.first },
                            targetFps = info.videoFps,
                            telemetry = telemetry,
                            gyroStabilizer = gyroStabilizer,
                            onHdrEvRequest = camera::setHdrAutoEvStops,
                        )
                        framePipeline = zoomer
                        applyStabilizerMode()
                        zoomer.start(surface, bufferSize)
                        val zoom = if (hlockActive) 1f else (camera.zoom ?: stops[selectedPair].first)
                        zoomer.setDisplayZoom(zoom)
                        zoomer.setHdrNrEnabled(videoHdrEnabled)
                        camera.faceListener = zoomer::onFaceDetected
                        dualPair = selectedPair
                        zoomer.setPair(dualPair) {}
                        camera.startDualVideoSession(dualStreams(zoomer, dualPair))
                    } else if (singleMainPipeline) {
                        telemetry.targetFps = info.videoFps
                        val zoomer = DualZoomPipeline(
                            info.videoSize,
                            info.videoSize,
                            sensorOrientation,
                            stops = listOf(1f),
                            targetFps = info.videoFps,
                            telemetry = telemetry,
                            gyroStabilizer = gyroStabilizer,
                            onHdrEvRequest = camera::setHdrAutoEvStops,
                        )
                        framePipeline = zoomer
                        applyStabilizerMode()
                        zoomer.start(surface, bufferSize)
                        zoomer.setDisplayZoom(if (hlockActive) 1f else (camera.zoom ?: 1f))
                        zoomer.setHdrNrEnabled(videoHdrEnabled)
                        camera.faceListener = zoomer::onFaceDetected
                        camera.startPipelineVideoSession(zoomer.surface(0))
                    } else if (usePipeline) {
                        gyroStabilizer.setMode(GyroStabilizer.Mode.OFF)
                        val blend = LensBlendPipeline(info.videoSize, sensorOrientation).also {
                            pipeline = it
                            framePipeline = it
                        }
                        blend.start(surface, bufferSize)
                        camera.zoom?.let(blend::setDisplayZoom)
                        camera.frameInfoListener = blend::onFrameInfo
                        camera.startPipelineVideoSession(blend.inputSurface)
                    } else {
                        gyroStabilizer.setMode(GyroStabilizer.Mode.OFF)
                        camera.startVideoSession(surface, recorder.surface)
                    }
                } else {
                    camera.startPhotoSession(surface)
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
                    Log.w(TAG, "Auxiliary camera ${currentLens.cameraId} refused, falling back to main")
                    currentLens = mainLens
                    currentZoom = null
                    getPreferences(MODE_PRIVATE).edit { putString(PREF_LENS, mainLens.key) }
                    restartCamera()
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
                // On a transient MediaTek HAL startup refusal, rest briefly and retry dual-lens ONCE
                // before ever falling back to single-camera (which lacks Gyro EIS & Horizon Lock).
                if (framePipeline is DualZoomPipeline && preferredDualPair != VIDEO_MODE_MAIN_60 && !horizonLockEnabled) {
                    if (!dualRetried) {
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
                    Log.w(TAG, "Dual-lens session refused twice, falling back to the single camera")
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
        val isGpuVideo = mode == Mode.VIDEO && !currentLens.front && framePipeline is DualZoomPipeline
        if (!isGpuVideo) {
            gyroStabilizer.setMode(GyroStabilizer.Mode.OFF)
            telemetry.eisTag = if (cameraStarted && camera.info.stabilization.electronic) "HW" else "OFF"
            return
        }
        val is60 = preferredDualPair == VIDEO_MODE_MAIN_60
        val hlock = horizonLockEnabled && gyroStabilizer.isHorizonLockAvailable
        val eisOn = camera.videoStabilizationEnabled
        val hwEis = (is60 || hlock) && cameraStarted && camera.info.stabilization.electronic
        when {
            hlock -> {
                // Horizon Lock always runs on single-stream 1x with MediaTek Hardware EIS;
                // GyroStabilizer adds pure zero-jelly 360-degree roll lock on top.
                gyroStabilizer.setMode(GyroStabilizer.Mode.HORIZON_LOCK_ONLY)
                telemetry.eisTag = if (hwEis) "HLOCK+HW" else "HLOCK"
            }
            is60 -> {
                gyroStabilizer.setMode(GyroStabilizer.Mode.OFF)
                telemetry.eisTag = if (hwEis) "HW" else "OFF"
            }
            eisOn && gyroStabilizer.isAvailable -> {
                gyroStabilizer.setMode(GyroStabilizer.Mode.EIS)
                telemetry.eisTag = "GYRO"
            }
            else -> {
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
        previewSurface?.release()
        previewSurface = null
    }

    private fun takePhoto() {
        binding.shutterButton.isEnabled = false
        flashViewfinder()
        captureJob = lifecycleScope.launch {
            try {
                val withRaw = rawEnabled && camera.info.rawSize != null
                val output = camera.capture(deviceOrientation, withRaw)
                val baseName = ImageSaver.newBaseName()
                val savedUri = try {
                    saver.saveJpeg(output.jpeg, baseName)
                } catch (e: Throwable) {
                    output.raw?.close()
                    throw e
                }
                output.raw?.let {
                    saver.saveDng(it, output.result, camera.characteristics, output.orientationDegrees, baseName)
                }
                onMediaSaved(savedUri, "image/jpeg")
                val message = if (output.raw != null) R.string.photo_saved_raw else R.string.photo_saved
                Toast.makeText(this@MainActivity, message, Toast.LENGTH_SHORT).show()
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
                binding.shutterButton.isEnabled = cameraStarted
            }
        }
    }

    private fun takeHdrPhoto(look: HdrMerger.Look) {
        binding.shutterButton.isEnabled = false
        setModeSwitchEnabled(false)
        flashViewfinder()
        showStatus(R.string.hdr_capturing)
        captureJob = lifecycleScope.launch {
            try {
                // Cap shutter at 1/30 s so moving subjects stay crisp across the bracket frames.
                val frames = camera.captureBracket(
                    deviceOrientation,
                    look.evSteps,
                    maxShutterNs = HDR_MAX_SHUTTER_NS,
                )
                val baseName = ImageSaver.newBaseName()
                val reference = look.evSteps.indexOf(0f)

                showStatus(R.string.hdr_processing)
                val start = SystemClock.elapsedRealtime()
                val merged = HdrMerger.merge(frames, reference, look)
                val description = "HDR ${look.name.lowercase()}, EV " + look.evSteps.joinToString("/") { "%+.0f".format(it) }
                val withExif = withContext(Dispatchers.IO) {
                    ExifCopier.copy(frames[reference], merged, cacheDir, description)
                }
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
                binding.statusText.visibility = View.GONE
                binding.shutterButton.isEnabled = cameraStarted
                setModeSwitchEnabled(true)
            }
        }
    }

    private fun takeMultiFrameNrPhoto() {
        binding.shutterButton.isEnabled = false
        setModeSwitchEnabled(false)
        flashViewfinder()
        showStatus(R.string.mfnr_capturing)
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
                val withExif = withContext(Dispatchers.IO) {
                    ExifCopier.copy(frames[reference], result.jpeg, cacheDir, description)
                }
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
            while (isActive) {
                val seconds = (SystemClock.elapsedRealtime() - start) / 1000
                binding.recordTime.text = getString(R.string.record_time, seconds / 60, seconds % 60)
                delay(250)
            }
        }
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
        const val PREF_GRID = "grid_mode"
        const val VIDEO_MODE_UW_MAIN = 0
        const val VIDEO_MODE_MAIN_TELE = 1
        const val VIDEO_MODE_MAIN_60 = 2
        const val SINGLE_60_MAX_ZOOM = 4f
        const val MFNR_FRAMES = 6
        // Keeps each handheld frame sharp; brighter scenes simply use their metered shutter.
        const val MFNR_MAX_SHUTTER_NS = 33_333_333L
        const val HDR_MAX_SHUTTER_NS = 33_333_333L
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
        // 0.6x -> 5x: swap 0.6x out for 5x right after entering 1x (~1.1x).
        const val DUAL_IN_SWITCH_FACTOR = 1.1f
        // 5x -> 0.6x: swap 5x out for 0.6x right after Tele fades out (~4.5x).
        const val DUAL_OUT_SWITCH_FACTOR = 0.90f
        const val DUAL_IN_PAIR_SWITCH_MIN_MS = 950L
        const val DUAL_CROSS_PAIR_MIN_MS = 1050L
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
