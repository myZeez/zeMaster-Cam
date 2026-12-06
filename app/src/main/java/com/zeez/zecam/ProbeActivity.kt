package com.zeez.zecam

import android.annotation.SuppressLint
import android.graphics.ImageFormat
import android.graphics.SurfaceTexture
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaRecorder
import android.view.Surface
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.ImageReader
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.util.Range
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlin.coroutines.resume

// TEMPORARY experiment, not for commit: can a third-party app get UW/tele at 60 fps the way the
// stock camera does (hidden camera 5, vendor session mode 0x8004)? Run with:
//   adb shell am start -n com.zeez.zecam/.ProbeActivity
@android.annotation.TargetApi(android.os.Build.VERSION_CODES.TIRAMISU)
class ProbeActivity : AppCompatActivity() {

    private val thread = HandlerThread("Probe").apply { start() }
    private val handler = Handler(thread.looper)
    private val manager by lazy { getSystemService(CameraManager::class.java) }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        lifecycleScope.launch {
            log("cameraIdList = ${manager.cameraIdList.toList()}")
            probeCamera5()
            // B first (the stock camera's own path: camera 5, vendor video mode), then A
            // (public camera 0 with MediaTek's advertised high-fps session parameter).
            describeKey("5", "sessionparams")
            describeKey("0", "sessionparams")
            // Logical session (like photo mode, at 1x / at 0.6x) -> dual pair: how long must it wait?
            val cases = listOf(
                Case("0", 0, hfps = false, zoom = 1f, width = 2560, height = 1440, fps = 30, yuv = false,
                    extras = listOf(Extra.TEXTURE), pauseAfter = 500),
                Case("0", 0, hfps = false, zoom = 1f, width = 2560, height = 1440, fps = 30, yuv = false,
                    extras = listOf(Extra.MAIN_TEX, Extra.TELE_TEX), pauseAfter = 12000),
                Case("0", 0, hfps = false, zoom = 0.6f, width = 2560, height = 1440, fps = 30, yuv = false,
                    extras = listOf(Extra.TEXTURE), pauseAfter = 5000),
                Case("0", 0, hfps = false, zoom = 1f, width = 2560, height = 1440, fps = 30, yuv = false,
                    extras = listOf(Extra.MAIN_TEX, Extra.UW_TEX), pauseAfter = 12000),
            )
            for (c in cases) {
                log("BEGIN $c")
                runCatching { measure(c) }.onFailure { log("$c -> FAILED: $it") }
                // Give a crashed HAL time to come back before the next case.
                delay(c.pauseAfter ?: if (c.record != null) 1500 else 12000)
            }
            log("DONE")
            finish()
        }
    }

    override fun onDestroy() {
        thread.quitSafely()
        super.onDestroy()
    }

    private suspend fun probeCamera5() {
        runCatching { manager.getCameraCharacteristics("5") }
            .onSuccess { log("camera 5 characteristics: readable") }
            .onFailure { log("camera 5 characteristics: $it") }
        runCatching { open("5").close() }
            .onSuccess { log("camera 5 open: OK") }
            .onFailure { log("camera 5 open: $it") }
    }

    private fun describe(id: String) = runCatching {
        val c = manager.getCameraCharacteristics(id)
        val map = c.get(android.hardware.camera2.CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)!!
        log("cam $id facing ${c.get(android.hardware.camera2.CameraCharacteristics.LENS_FACING)}, physical ${c.physicalCameraIds}")
        log("cam $id zoom ${c.get(android.hardware.camera2.CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE)}, " +
            "fps ${c.get(android.hardware.camera2.CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)?.toList()}")
        log("cam $id JPEG max ${map.getOutputSizes(ImageFormat.JPEG).maxBy { it.width * it.height }}, " +
            "RAW ${map.getOutputSizes(ImageFormat.RAW_SENSOR)?.toList()}, " +
            "highRes JPEG ${map.getHighResolutionOutputSizes(ImageFormat.JPEG)?.toList()}")
        log("cam $id caps ${c.get(android.hardware.camera2.CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)?.toList()}")
    }.onFailure { log("describe $id failed: $it") }

    @SuppressLint("MissingPermission")
    private suspend fun open(id: String): CameraDevice = suspendCancellableCoroutine { cont ->
        manager.openCamera(id, object : CameraDevice.StateCallback() {
            override fun onOpened(camera: CameraDevice) = cont.resume(camera)
            override fun onDisconnected(camera: CameraDevice) {
                camera.close()
                if (cont.isActive) cont.resumeWith(Result.failure(IllegalStateException("disconnected")))
            }
            override fun onError(camera: CameraDevice, error: Int) {
                camera.close()
                if (cont.isActive) cont.resumeWith(Result.failure(IllegalStateException("error $error")))
            }
        }, handler)
    }

    private data class Case(
        val id: String,
        val opMode: Int,
        val hfps: Boolean,
        val zoom: Float,
        val width: Int,
        val height: Int,
        val noTeleFallback: Boolean = false,
        val fps: Int = 60,
        val yuv: Boolean = true,
        val extras: List<Extra> = emptyList(),
        val preOpen: String? = null,
        val opKey: Boolean = false,
        val eis: Eis = Eis.NONE,
        val snapshot: String? = null,
        /** Bit 1: teleFallback.enable = 0, bit 2: teleFallback.isDisable = 1. */
        val teleKeys: Int = 0,
        /** Record this case to filesDir/<name>.mp4 through the PERSISTENT surface. */
        val record: String? = null,
        /** Bit 1: xiaomi.sat.targetzoom = 0, bit 2: xiaomi.video.recordControl = 0, bit 4: OIS off. */
        val stock: Int = 0,
        val clientName: String? = null,
        /** Pause after this case before the next one (ms); default lets a crashed HAL recover. */
        val pauseAfter: Long? = null,
        /** Per-extra stream size, overriding width x height. */
        val sizes: Map<Extra, android.util.Size> = emptyMap(),
        /** Zoom via SCALER_CROP_REGION: centred 1/cropFactor of the active array. */
        val cropFactor: Float? = null,
        /** com.mediatek.multicamfeature.multiCamZoomValue */
        val mtkZoom: Float? = null,
        /** Zoom in the session parameters, if different from the starting request zoom. */
        val sessionZoom: Float? = null,
        /** After 1.5 s, ease the request zoom to this over ~0.5 s (like the app's lens buttons). */
        val animateTo: Float? = null,
        val animateTo2: Float? = null,
    ) {
        override fun toString() =
            "cam $id op 0x${opMode.toString(16)} hfps=$hfps zoom $zoom ${width}x$height ${fps}fps noTeleFallback=$noTeleFallback yuv=$yuv extras=$extras sizes=$sizes preOpen=$preOpen opKey=$opKey eis=$eis"
    }

    /** Second output next to the YUV reader: a GPU texture (preview-like) or a video encoder's input. */
    private enum class Extra { TEXTURE, ENCODER, PERSISTENT, UW_PHYS, TELE_PHYS, MAIN_TEX, UW_TEX, TELE_TEX }

    /** Where CONTROL_VIDEO_STABILIZATION_MODE = PREVIEW_STABILIZATION is set. */
    private enum class Eis { NONE, BOTH, REQUEST_ONLY, ON, VENDOR }

    private class ExtraOutput(
        val surface: Surface,
        val persistent: Boolean = false,
        val physicalId: String? = null,
        val release: () -> Unit,
    )

    private fun extraOutput(c: Case, extra: Extra): ExtraOutput = when (extra) {
        Extra.TEXTURE -> {
            val texture = SurfaceTexture(false).apply { setDefaultBufferSize(c.width, c.height) }
            val surface = Surface(texture)
            ExtraOutput(surface) { surface.release(); texture.release() }
        }
        Extra.ENCODER -> {
            val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_HEVC, c.width, c.height).apply {
                setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
                setInteger(MediaFormat.KEY_BIT_RATE, 20_000_000)
                setInteger(MediaFormat.KEY_FRAME_RATE, c.fps)
                setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
            }
            val codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_HEVC)
            codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            val surface = codec.createInputSurface()
            ExtraOutput(surface) { surface.release(); codec.release() }
        }
        // Exactly what zeMaster's VideoRecorder hands the camera.
        // Small stream straight from one physical lens: keeps that sensor streaming ("standby").
        // Full-size GPU stream straight from one physical lens.
        Extra.MAIN_TEX, Extra.UW_TEX, Extra.TELE_TEX -> {
            val size = c.sizes[extra] ?: android.util.Size(c.width, c.height)
            val texture = SurfaceTexture(false).apply { setDefaultBufferSize(size.width, size.height) }
            val surface = Surface(texture)
            val id = when (extra) { Extra.MAIN_TEX -> "2"; Extra.UW_TEX -> "3"; else -> "4" }
            ExtraOutput(surface, physicalId = id) { surface.release(); texture.release() }
        }
        Extra.UW_PHYS, Extra.TELE_PHYS -> {
            val r = ImageReader.newInstance(640, 480, ImageFormat.YUV_420_888, 3)
            r.setOnImageAvailableListener({ it.acquireLatestImage()?.close() }, handler)
            ExtraOutput(r.surface, physicalId = if (extra == Extra.UW_PHYS) "3" else "4") { r.close() }
        }
        Extra.PERSISTENT -> {
            val surface = MediaCodec.createPersistentInputSurface()
            val scratch = java.io.File(cacheDir, "probe_init.mp4")
            MediaRecorder(this).apply {
                setVideoSource(MediaRecorder.VideoSource.SURFACE)
                setOutputFormat(MediaRecorder.OutputFormat.MPEG_4)
                setVideoEncoder(MediaRecorder.VideoEncoder.HEVC)
                setVideoSize(c.width, c.height)
                setVideoFrameRate(c.fps)
                setVideoEncodingBitRate(c.width * c.height * c.fps / 5)
                setInputSurface(surface)
                setOutputFile(scratch.absolutePath)
                prepare()
                release()
            }
            scratch.delete()
            ExtraOutput(surface, persistent = true) { surface.release() }
        }
    }

    private fun describeKey(id: String, fragment: String) {
        val c = manager.getCameraCharacteristics(id)
        (c.availableSessionKeys + c.availableCaptureRequestKeys).filter { it.name.contains(fragment, true) }
            .distinctBy { it.name }
            .forEach { log("cam $id key ${it.name}") }
    }

    @Suppress("UNCHECKED_CAST")
    private fun CaptureRequest.Builder.setVendorFloat(id: String, name: String, value: Float) {
        val c = manager.getCameraCharacteristics(id)
        val key = (c.availableSessionKeys + c.availableCaptureRequestKeys).firstOrNull { it.name == name }
            ?: run { log("vendor key $name not found"); return }
        runCatching { set(key as CaptureRequest.Key<FloatArray>, floatArrayOf(value)) }
            .onSuccess { log("set $name=$value (float[])") }
            .onFailure { runCatching { set(key as CaptureRequest.Key<Float>, value) }.onSuccess { log("set $name=$value (float)") }.onFailure { log("could not set $name: $it") } }
    }

    /** Vendor tags have no public type; try the usual array encodings until one marshals. */
    private fun CaptureRequest.Builder.setVendor(id: String, fragment: String, value: Int): Boolean {
        val c = manager.getCameraCharacteristics(id)
        val key = (c.availableSessionKeys + c.availableCaptureRequestKeys).firstOrNull { it.name == fragment }
            ?: return false.also { log("vendor key *$fragment* not found on cam $id") }
        val attempts = listOf<() -> Unit>(
            { @Suppress("UNCHECKED_CAST") set(key as CaptureRequest.Key<IntArray>, intArrayOf(value)) },
            { @Suppress("UNCHECKED_CAST") set(key as CaptureRequest.Key<ByteArray>, byteArrayOf(value.toByte())) },
            { @Suppress("UNCHECKED_CAST") set(key as CaptureRequest.Key<Int>, value) },
            { @Suppress("UNCHECKED_CAST") set(key as CaptureRequest.Key<Byte>, value.toByte()) },
        )
        for ((i, attempt) in attempts.withIndex()) {
            if (runCatching { attempt() }.isSuccess) {
                log("set ${key.name}=$value via encoding #$i")
                return true
            }
        }
        log("could not set ${key.name}")
        return false
    }

    // MediaTek declares this vendor tag as an int32 array.
    @Suppress("UNCHECKED_CAST")
    private fun hfpsKey(id: String): CaptureRequest.Key<IntArray>? =
        manager.getCameraCharacteristics(id).availableSessionKeys
            .firstOrNull { it.name == "com.mediatek.streamingfeature.hfpsMode" } as CaptureRequest.Key<IntArray>?

    private fun CaptureRequest.Builder.applyCase(c: Case, key: CaptureRequest.Key<IntArray>?, session: Boolean = false) {
        if (c.eis == Eis.ON) set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_ON)
        if (c.eis == Eis.VENDOR) {
            val chars = manager.getCameraCharacteristics(c.id)
            (chars.availableSessionKeys + chars.availableCaptureRequestKeys).map { it.name }.distinct()
                .filter { it.endsWith(".eismode", true) || it.endsWith(".previeweis", true) }
                .forEach { setVendor(c.id, it, 1) }
        }
        if (c.eis == Eis.BOTH || (c.eis == Eis.REQUEST_ONLY && !session)) {
            set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_PREVIEW_STABILIZATION)
        }
        set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, Range(c.fps, c.fps))
        set(CaptureRequest.CONTROL_ZOOM_RATIO, c.zoom)
        if (c.hfps && key != null) set(key, intArrayOf(1))
        if (c.opKey) setVendor(c.id, "com.xiaomi.sessionparams.operation", c.opMode)
        c.cropFactor?.let { k ->
            val a = manager.getCameraCharacteristics(c.id).get(android.hardware.camera2.CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)!!
            val w = (a.width() / k).toInt(); val h = (a.height() / k).toInt()
            set(CaptureRequest.SCALER_CROP_REGION, android.graphics.Rect((a.width() - w) / 2, (a.height() - h) / 2, (a.width() + w) / 2, (a.height() + h) / 2))
        }
        c.mtkZoom?.let { z ->
            setVendorFloat(c.id, "com.mediatek.multicamfeature.multiCamZoomValue", z)
        }
        c.clientName?.let { name ->
            val chars = manager.getCameraCharacteristics(c.id)
            @Suppress("UNCHECKED_CAST")
            val key = chars.availableSessionKeys.firstOrNull { it.name == "com.xiaomi.sessionparams.clientName" } as CaptureRequest.Key<ByteArray>?
            if (key != null) { set(key, (name + "\u0000").toByteArray()); log("set clientName=$name") } else log("clientName key not found")
        }
        if (c.stock and 1 != 0) setVendorFloat(c.id, "xiaomi.sat.targetzoom", 0f)
        if (c.stock and 2 != 0) setVendor(c.id, "xiaomi.video.recordControl", 0)
        if (c.stock and 4 != 0) set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_OFF)
        val tele = if (c.noTeleFallback) 3 else c.teleKeys
        if (tele and 1 != 0) setVendor(c.id, "com.xiaomi.camera.teleFallback.enable", 0)
        if (tele and 2 != 0) setVendor(c.id, "com.xiaomi.teleFallback.isDisable", 1)
    }

    /** A short regular session on [id], like zeMaster's photo preview before switching to video. */
    private suspend fun warmUp(id: String) {
        val camera = open(id)
        val reader = ImageReader.newInstance(1920, 1440, ImageFormat.YUV_420_888, 4)
        reader.setOnImageAvailableListener({ it.acquireLatestImage()?.close() }, handler)
        try {
            val session = suspendCancellableCoroutine<CameraCaptureSession> { cont ->
                camera.createCaptureSession(SessionConfiguration(
                    SessionConfiguration.SESSION_REGULAR,
                    listOf(OutputConfiguration(reader.surface)),
                    { handler.post(it) },
                    object : CameraCaptureSession.StateCallback() {
                        override fun onConfigured(session: CameraCaptureSession) = cont.resume(session)
                        override fun onConfigureFailed(session: CameraCaptureSession) {
                            cont.resumeWith(Result.failure(IllegalStateException("warm-up configure failed")))
                        }
                    },
                ))
            }
            session.setRepeatingRequest(
                camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply { addTarget(reader.surface) }.build(),
                null, handler,
            )
            delay(1500)
            session.close()
            log("warm-up on cam $id done")
        } finally {
            camera.close()
            reader.close()
        }
        delay(500)
    }

    private suspend fun measure(c: Case) {
        c.preOpen?.let { warmUp(it) }
        val key = if (c.hfps) hfpsKey(c.id) else null
        if (c.hfps) log("hfpsMode key on cam ${c.id}: ${key?.name ?: "NOT FOUND"}")
        val camera = open(c.id)
        val reader = ImageReader.newInstance(c.width, c.height, ImageFormat.YUV_420_888, 4)
        val saveNext = java.util.concurrent.atomic.AtomicBoolean(false)
        reader.setOnImageAvailableListener({ r ->
            val image = r.acquireLatestImage() ?: return@setOnImageAvailableListener
            image.use { if (saveNext.getAndSet(false)) saveJpeg(it, c.snapshot!!) }
        }, handler)
        val extras = c.extras.map { extraOutput(c, it) }
        val outputs = listOfNotNull(reader.surface.takeIf { c.yuv }) + extras.map { it.surface }
        try {
            val sessionParams = camera.createCaptureRequest(CameraDevice.TEMPLATE_RECORD).apply {
                applyCase(c, key, session = true)
                c.sessionZoom?.let { set(CaptureRequest.CONTROL_ZOOM_RATIO, it) }
            }.build()
            val session = suspendCancellableCoroutine<CameraCaptureSession> { cont ->
                val config = SessionConfiguration(
                    c.opMode,
                    listOfNotNull(reader.surface.takeIf { c.yuv }?.let(::OutputConfiguration)) +
                        extras.map { e -> OutputConfiguration(e.surface).apply { e.physicalId?.let(::setPhysicalCameraId) } },
                    { handler.post(it) },
                    object : CameraCaptureSession.StateCallback() {
                        override fun onConfigured(session: CameraCaptureSession) = cont.resume(session)
                        override fun onConfigureFailed(session: CameraCaptureSession) {
                            cont.resumeWith(Result.failure(IllegalStateException("configure failed")))
                        }
                    },
                )
                config.sessionParameters = sessionParams
                camera.createCaptureSession(config)
            }
            val recorder = c.record?.let { name ->
                MediaRecorder(this).apply {
                    setVideoSource(MediaRecorder.VideoSource.SURFACE)
                    setOutputFormat(MediaRecorder.OutputFormat.MPEG_4)
                    setVideoEncoder(MediaRecorder.VideoEncoder.HEVC)
                    setVideoSize(c.width, c.height)
                    setVideoFrameRate(c.fps)
                    setVideoEncodingBitRate(c.width * c.height * c.fps / 5)
                    setInputSurface(extras.first { it.persistent }.surface)
                    setOutputFile(java.io.File(filesDir, "$name.mp4").absolutePath)
                    prepare()
                    start()
                }
            }
            val timestamps = ArrayList<Long>()
            val active = LinkedHashMap<String?, Int>()
            val lastActive = java.util.concurrent.atomic.AtomicReference<String?>(null)
            val request = camera.createCaptureRequest(CameraDevice.TEMPLATE_RECORD).apply {
                outputs.forEach(::addTarget)
                applyCase(c, key)
            }.build()
            val callback = object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, result: TotalCaptureResult) {
                    result.get(CaptureResult.SENSOR_TIMESTAMP)?.let { synchronized(timestamps) { timestamps += it } }
                    if (result.frameNumber % 60 == 50L) {
                        log("  frame ${result.frameNumber}: active ${result.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID)} " +
                            "zoom ${result.get(CaptureResult.CONTROL_ZOOM_RATIO)} crop ${result.get(CaptureResult.SCALER_CROP_REGION)} " +
                            "focal ${result.get(CaptureResult.LENS_FOCAL_LENGTH)} eis ${result.get(CaptureResult.CONTROL_VIDEO_STABILIZATION_MODE)}")
                        result.physicalCameraTotalResults.forEach { (id, p) ->
                            val array = manager.getCameraCharacteristics(id).get(android.hardware.camera2.CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
                            log("    physical $id: crop ${p.get(CaptureResult.SCALER_CROP_REGION)} of array $array, " +
                                "focal ${p.get(CaptureResult.LENS_FOCAL_LENGTH)}, zoom ${p.get(CaptureResult.CONTROL_ZOOM_RATIO)}")
                        }
                    }
                    val physical = result.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID)
                    synchronized(active) { active[physical] = (active[physical] ?: 0) + 1 }
                    if (physical != lastActive.getAndSet(physical)) {
                        log("  t=${android.os.SystemClock.elapsedRealtime()} active -> $physical (result zoom ${result.get(CaptureResult.CONTROL_ZOOM_RATIO)})")
                    }
                }
            }
            session.setRepeatingRequest(request, callback, handler)
            // Ease the request zoom like the app; log when it crosses a lens threshold.
            suspend fun animate(from: Float, to: Float) {
                val steps = 15
                var prev = from
                for (i in 1..steps) {
                    val f = i.toFloat() / steps
                    val eased = f * f * (3 - 2 * f)
                    val z = Math.exp(Math.log(from.toDouble()) + (Math.log(to.toDouble()) - Math.log(from.toDouble())) * eased).toFloat()
                    for (mark in listOf(1f, 5f)) {
                        if ((prev < mark && z >= mark) || (prev >= mark && z < mark)) {
                            log("  t=${android.os.SystemClock.elapsedRealtime()} request crossed ${mark}x ($prev -> $z)")
                        }
                    }
                    prev = z
                    session.setRepeatingRequest(camera.createCaptureRequest(CameraDevice.TEMPLATE_RECORD).apply {
                        outputs.forEach(::addTarget); applyCase(c, key); set(CaptureRequest.CONTROL_ZOOM_RATIO, z)
                    }.build(), callback, handler)
                    delay(33)
                }
                log("animated $from -> $to")
            }
            c.animateTo?.let { to ->
                delay(1500)
                animate(c.zoom, to)
                c.animateTo2?.let { to2 ->
                    delay(1500)
                    animate(to, to2)
                }
            }
            delay(if (recorder != null) 6000 else 3500)
            recorder?.run { stop(); release(); log("recorded ${c.record}.mp4") }
            if (c.snapshot != null) {
                saveNext.set(true)
                delay(500)
            }
            session.stopRepeating()
            val ts = synchronized(timestamps) { timestamps.drop(30) } // skip start-up / AE settling
            val fps = if (ts.size > 1) (ts.size - 1) * 1e9 / (ts.last() - ts.first()) else 0.0
            val gaps = ts.zipWithNext { a, b -> (b - a) / 1_000_000 }
            log("GAPS ${c.eis}: max ${gaps.maxOrNull()} ms, >45 ms: ${gaps.filter { it > 45 }}")
            log("RESULT $c -> %.1f fps over ${ts.size} frames, active physical ${synchronized(active) { active.toMap() }}".format(fps))
            session.close()
        } finally {
            camera.close()
            reader.close()
            extras.forEach { it.release() }
        }
    }

    /** YUV_420_888 -> NV21 -> JPEG in filesDir (pull with run-as). */
    private fun saveJpeg(image: android.media.Image, name: String) {
        val w = image.width
        val h = image.height
        val nv21 = ByteArray(w * h * 3 / 2)
        val y = image.planes[0]
        for (row in 0 until h) {
            y.buffer.position(row * y.rowStride)
            y.buffer.get(nv21, row * w, w)
        }
        val u = image.planes[1]
        val v = image.planes[2]
        var o = w * h
        for (row in 0 until h / 2) for (col in 0 until w / 2) {
            nv21[o++] = v.buffer.get(row * v.rowStride + col * v.pixelStride)
            nv21[o++] = u.buffer.get(row * u.rowStride + col * u.pixelStride)
        }
        val file = java.io.File(filesDir, "$name.jpg")
        file.outputStream().use { android.graphics.YuvImage(nv21, ImageFormat.NV21, w, h, null).compressToJpeg(android.graphics.Rect(0, 0, w, h), 92, it) }
        log("saved ${file.name}")
    }

    private fun log(message: String) = Log.i("zeProbe", message)
}