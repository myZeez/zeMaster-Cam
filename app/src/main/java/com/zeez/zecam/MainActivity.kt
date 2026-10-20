package com.zeez.zecam

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.SurfaceTexture
import android.os.Build
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.graphics.Typeface
import android.view.Gravity
import android.view.OrientationEventListener
import android.view.Surface
import android.view.TextureView
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.updatePadding
import androidx.lifecycle.lifecycleScope
import com.zeez.zecam.camera.CameraController
import com.zeez.zecam.camera.CameraController.Mode
import com.zeez.zecam.camera.ImageSaver
import com.zeez.zecam.camera.Lens
import com.zeez.zecam.camera.VideoRecorder
import com.zeez.zecam.databinding.ActivityMainBinding
import com.zeez.zecam.hdr.ExifCopier
import com.zeez.zecam.hdr.HdrMerger
import com.zeez.zecam.hdr.MultiFrameDenoise
import com.zeez.zecam.ui.ManualControlsPanel
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var camera: CameraController
    private lateinit var saver: ImageSaver
    private lateinit var orientationListener: OrientationEventListener
    private lateinit var controlsPanel: ManualControlsPanel

    private var mode = Mode.PHOTO
    private var cameraStarted = false
    private var cameraJob: Job? = null
    private var captureJob: Job? = null
    private var timerJob: Job? = null
    private var previewSurface: Surface? = null
    private var videoRecorder: VideoRecorder? = null
    private var deviceOrientation = OrientationEventListener.ORIENTATION_UNKNOWN
    private var rawEnabled = true
    private var rawAvailable = false
    /** Multi-frame processing for photo mode; the toggle cycles through these in order. */
    private enum class Processing(val label: Int) {
        NONE(R.string.hdr),
        HDR_NATURAL(R.string.hdr),
        HDR_BRIGHT(R.string.hdr_bright),
        MULTI_FRAME_NR(R.string.mfnr),
    }

    private var processing = Processing.NONE
    private lateinit var currentLens: Lens
    private var shownActivePhysicalId: String? = null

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
        saver = ImageSaver(applicationContext)
        controlsPanel = ManualControlsPanel(binding) { camera.applySettings(it) }
        camera.liveListener = { values ->
            controlsPanel.onLiveValues(values)
            if (values.activePhysicalId != shownActivePhysicalId) {
                shownActivePhysicalId = values.activePhysicalId
                if (cameraStarted) binding.infoText.text = infoLine(camera.info)
            }
        }

        val basePadding = (24 * resources.displayMetrics.density).toInt()
        ViewCompat.setOnApplyWindowInsetsListener(binding.root) { _, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            binding.infoText.updatePadding(top = bars.top + basePadding / 3)
            binding.controls.updatePadding(bottom = bars.bottom + basePadding)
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

            override fun onSurfaceTextureSizeChanged(texture: SurfaceTexture, width: Int, height: Int) = Unit
            override fun onSurfaceTextureDestroyed(texture: SurfaceTexture) = true
            override fun onSurfaceTextureUpdated(texture: SurfaceTexture) = Unit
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
        binding.modeToggle.setOnClickListener { switchMode() }

        val prefs = getPreferences(MODE_PRIVATE)
        rawEnabled = prefs.getBoolean(PREF_RAW, true)
        processing = Processing.entries.getOrNull(prefs.getInt(PREF_PROCESSING, 0)) ?: Processing.NONE
        binding.rawToggle.setOnClickListener {
            rawEnabled = !rawEnabled
            prefs.edit().putBoolean(PREF_RAW, rawEnabled).apply()
            updateModeUi()
        }
        binding.hdrToggle.setOnClickListener {
            processing = Processing.entries[(processing.ordinal + 1) % Processing.entries.size]
            prefs.edit().putInt(PREF_PROCESSING, processing.ordinal).apply()
            updateModeUi()
        }

        val savedLens = prefs.getString(PREF_LENS, null)
        currentLens = camera.lenses.firstOrNull { it.key == savedLens } ?: camera.lenses.first()
        buildLensButtons()

        updateModeUi()
        if (!hasPermissions()) permissionLauncher.launch(requiredPermissions)
    }

    override fun onResume() {
        super.onResume()
        orientationListener.enable()
        startCameraIfReady()
    }

    override fun onPause() {
        orientationListener.disable()
        stopCamera()
        super.onPause()
    }

    override fun onDestroy() {
        videoRecorder?.release()
        camera.release()
        saver.release()
        super.onDestroy()
    }

    private fun hasPermissions() = requiredPermissions.all(::isGranted)

    private fun isGranted(permission: String) =
        ContextCompat.checkSelfPermission(this, permission) == PackageManager.PERMISSION_GRANTED

    private fun buildLensButtons() {
        val gap = (6 * resources.displayMetrics.density).toInt()
        binding.lensRow.removeAllViews()
        camera.lenses.forEach { lens ->
            val button = TextView(this).apply {
                text = lens.label
                setBackgroundResource(R.drawable.auto_button_bg)
                setTextColor(ContextCompat.getColorStateList(this@MainActivity, R.color.auto_button_text))
                textSize = 12f
                setTypeface(typeface, Typeface.BOLD)
                gravity = Gravity.CENTER
                setPadding(gap * 2, gap, gap * 2, gap)
                tag = lens.key
                setOnClickListener { switchLens(lens) }
            }
            val params = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply {
                marginStart = gap
                marginEnd = gap
            }
            binding.lensRow.addView(button, params)
        }
        refreshLensButtons()
    }

    private fun refreshLensButtons() {
        for (i in 0 until binding.lensRow.childCount) {
            val child = binding.lensRow.getChildAt(i)
            child.isSelected = child.tag == currentLens.key
        }
    }

    private fun switchLens(lens: Lens) {
        val busy = videoRecorder?.isRecording == true || captureJob?.isActive == true
        if (lens == currentLens || busy) return
        currentLens = lens
        getPreferences(MODE_PRIVATE).edit().putString(PREF_LENS, lens.key).apply()
        refreshLensButtons()
        stopCamera()
        startCameraIfReady()
    }

    private fun switchMode() {
        if (videoRecorder?.isRecording == true) return
        mode = if (mode == Mode.PHOTO) Mode.VIDEO else Mode.PHOTO
        if (mode == Mode.VIDEO && !isGranted(Manifest.permission.RECORD_AUDIO)) {
            audioPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
        }
        stopCamera()
        updateModeUi()
        startCameraIfReady()
    }

    private fun updateModeUi() {
        val video = mode == Mode.VIDEO
        binding.modeToggle.setText(if (video) R.string.mode_video else R.string.mode_photo)
        binding.modeToggle.isSelected = video
        binding.rawToggle.visibility = if (!video && rawAvailable) View.VISIBLE else View.GONE
        binding.rawToggle.isSelected = rawEnabled
        // HDR output is a merged JPEG only, so RAW is greyed out while HDR is on.
        binding.rawToggle.alpha = if (processing != Processing.NONE) 0.35f else 1f
        binding.hdrToggle.visibility = if (video) View.GONE else View.VISIBLE
        binding.hdrToggle.isSelected = processing != Processing.NONE
        binding.hdrToggle.setText(processing.label)
        binding.shutterButton.setBackgroundResource(
            if (video) R.drawable.record_button else R.drawable.shutter_button
        )
        controlsPanel.setMaxExposure(if (video) CameraController.VIDEO_FRAME_NS else null)
    }

    private fun startCameraIfReady() {
        if (cameraStarted || !hasPermissions() || !binding.viewFinder.isAvailable) return
        cameraStarted = true

        cameraJob = lifecycleScope.launch {
            try {
                shownActivePhysicalId = null
                val info = camera.selectLens(currentLens, forVideo = mode == Mode.VIDEO)
                rawAvailable = info.rawSize != null
                updateModeUi()
                controlsPanel.bind(camera.capabilities)
                camera.applySettings(controlsPanel.settings)

                val previewSize = if (mode == Mode.VIDEO) info.videoPreviewSize else info.previewSize
                // Sensor sizes are landscape; the UI is locked to portrait.
                binding.viewFinder.setAspectRatio(previewSize.height, previewSize.width)
                val texture = binding.viewFinder.surfaceTexture ?: return@launch
                texture.setDefaultBufferSize(previewSize.width, previewSize.height)
                val surface = Surface(texture).also { previewSurface = it }

                camera.open()
                if (mode == Mode.VIDEO) {
                    val recorder = videoRecorder?.takeIf { it.size == info.videoSize }
                        ?: VideoRecorder(applicationContext, info.videoSize, CameraController.VIDEO_FPS).also {
                            videoRecorder?.release()
                            videoRecorder = it
                        }
                    camera.startVideoSession(surface, recorder.surface)
                } else {
                    camera.startPhotoSession(surface)
                }

                binding.infoText.text = infoLine(info)
                binding.shutterButton.isEnabled = true
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Gagal membuka kamera", e)
                Toast.makeText(
                    this@MainActivity,
                    getString(R.string.camera_error, e.message),
                    Toast.LENGTH_LONG,
                ).show()
            }
        }
    }

    private fun infoLine(info: CameraController.Info): String {
        val lens = info.lens
        val viaZoom = mode == Mode.VIDEO && lens.physicalId != null
        val source = when {
            viaZoom -> "cam ${lens.cameraId} zoom"
            lens.physicalId != null -> "cam ${lens.cameraId}/fisik ${lens.physicalId}"
            else -> "cam ${lens.cameraId}"
        }
        val head = getString(R.string.app_name) + "  ·  ${lens.label} ${lens.equivalentFocalMm}mm ($source)  ·  " +
            "${info.hardwareLevel}  ·  "
        return if (mode == Mode.VIDEO) {
            head + "VIDEO ${info.videoSize.width}×${info.videoSize.height} ${CameraController.VIDEO_FPS}fps HEVC" +
                (if (viaZoom) activeLensNote(lens) else "")
        } else {
            val raw = info.rawSize?.let { "  ·  RAW ${it.width}×${it.height}" } ?: ""
            head + "JPEG ${info.jpegSize.width}×${info.jpegSize.height}" + raw
        }
    }

    /** In zoom-ratio video the HAL picks the lens; say which one it really is using. */
    private fun activeLensNote(selected: Lens): String {
        val active = shownActivePhysicalId ?: return "  ·  aktif: ?"
        val activeLens = camera.lenses.firstOrNull { it.physicalId == active }
        return if (activeLens == selected) {
            "  ·  aktif: ${selected.label} (fisik $active)"
        } else {
            "  ·  aktif: crop dari ${activeLens?.label ?: "1×"} (fisik $active)"
        }
    }

    private fun stopCamera() {
        if (videoRecorder?.isRecording == true) stopRecording()
        captureJob?.cancel()
        cameraJob?.cancel()
        cameraStarted = false
        binding.shutterButton.isEnabled = false
        camera.close()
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
                try {
                    saver.saveJpeg(output.jpeg, baseName)
                } catch (e: Throwable) {
                    output.raw?.close()
                    throw e
                }
                output.raw?.let {
                    saver.saveDng(it, output.result, camera.characteristics, output.orientationDegrees, baseName)
                }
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
        binding.modeToggle.isEnabled = false
        flashViewfinder()
        showStatus(R.string.hdr_capturing)
        captureJob = lifecycleScope.launch {
            try {
                val frames = camera.captureBracket(deviceOrientation, look.evSteps)
                val baseName = ImageSaver.newBaseName()
                val reference = look.evSteps.indexOf(0f)
                saver.saveJpeg(frames[reference], baseName)

                showStatus(R.string.hdr_processing)
                val start = SystemClock.elapsedRealtime()
                val merged = HdrMerger.merge(frames, reference, look)
                val description = "HDR ${look.name.lowercase()}, EV " + look.evSteps.joinToString("/") { "%+.0f".format(it) }
                val withExif = withContext(Dispatchers.IO) {
                    ExifCopier.copy(frames[reference], merged, cacheDir, description)
                }
                saver.saveJpeg(withExif, baseName + "_HDR")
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
                binding.modeToggle.isEnabled = true
            }
        }
    }

    private fun takeMultiFrameNrPhoto() {
        binding.shutterButton.isEnabled = false
        binding.modeToggle.isEnabled = false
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
                saver.saveJpeg(withExif, ImageSaver.newBaseName() + "_MFNR")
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
                binding.modeToggle.isEnabled = true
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
            camera.setRecording(true)
        } catch (e: Exception) {
            Log.e(TAG, "Gagal mulai merekam", e)
            Toast.makeText(this, getString(R.string.video_failed, e.message), Toast.LENGTH_LONG).show()
            return
        }
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        binding.shutterButton.isActivated = true
        binding.modeToggle.isEnabled = false
        startTimer()
    }

    private fun stopRecording() {
        val recorder = videoRecorder ?: return
        camera.setRecording(false)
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
        binding.modeToggle.isEnabled = true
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
        const val MFNR_FRAMES = 6
        // Keeps each handheld frame sharp; brighter scenes simply use their metered shutter.
        const val MFNR_MAX_SHUTTER_NS = 33_333_333L    }
}
