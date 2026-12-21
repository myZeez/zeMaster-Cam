package com.zeez.zecam.camera

import android.annotation.SuppressLint
import android.content.ContentValues
import android.content.Context
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaRecorder
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.os.ParcelFileDescriptor
import android.provider.MediaStore
import android.util.Log
import android.util.Size
import android.view.Surface
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Records HEVC video from a persistent input surface. The surface outlives individual
 * recordings, so the camera session can include it once and recording can start/stop
 * without rebuilding the session.
 */
class VideoRecorder(
    private val context: Context,
    val size: Size,
    val fps: Int = 30,
    val hdr10Hlg: Boolean = false,
) {

    val surface: Surface = MediaCodec.createPersistentInputSurface()

    private var recorder: MediaRecorder? = null
    private var output: Pair<Uri, ParcelFileDescriptor>? = null
    var lastBaseName: String? = null
        private set

    val isRecording: Boolean
        get() = recorder != null

    init {
        // Preparing once gives the persistent surface its buffer size before the camera uses it.
        val scratch = File(context.cacheDir, "recorder_init.mp4")
        val initRecorder = newRecorder(withAudio = false)
        try {
            initRecorder.setOutputFile(scratch.absolutePath)
            initRecorder.prepare()
        } finally {
            initRecorder.release()
            scratch.delete()
        }
    }

    fun start(orientationHint: Int, withAudio: Boolean) {
        check(recorder == null) { "Sudah merekam" }
        val (uri, pfd) = createEntry()
        try {
            recorder = newRecorder(withAudio).apply {
                setOutputFile(pfd.fileDescriptor)
                setOrientationHint(orientationHint)
                prepare()
                start()
            }
            output = uri to pfd
        } catch (e: Exception) {
            recorder?.release()
            recorder = null
            pfd.close()
            context.contentResolver.delete(uri, null, null)
            throw e
        }
    }

    /** Stops and publishes the recording; returns null if it was too short to contain a frame. */
    fun stop(): Uri? {
        val r = recorder ?: return null
        val (uri, pfd) = output!!
        recorder = null
        output = null

        val ok = try {
            r.stop()
            true
        } catch (e: RuntimeException) {
            Log.w(TAG, "Rekaman kosong", e)
            false
        } finally {
            r.release()
            pfd.close()
        }

        val resolver = context.contentResolver
        if (!ok) {
            resolver.delete(uri, null, null)
            return null
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            resolver.update(uri, ContentValues().apply { put(MediaStore.Video.Media.IS_PENDING, 0) }, null, null)
        }
        return uri
    }

    fun release() {
        if (isRecording) stop()
        surface.release()
    }

    private fun newRecorder(withAudio: Boolean): MediaRecorder {
        val r = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) MediaRecorder(context) else {
            @Suppress("DEPRECATION")
            MediaRecorder()
        }
        if (withAudio) r.setAudioSource(MediaRecorder.AudioSource.CAMCORDER)
        r.setVideoSource(MediaRecorder.VideoSource.SURFACE)
        r.setOutputFormat(MediaRecorder.OutputFormat.MPEG_4)
        r.setVideoEncoder(MediaRecorder.VideoEncoder.HEVC)
        if (hdr10Hlg && Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            r.setVideoEncodingProfileLevel(
                MediaCodecInfo.CodecProfileLevel.HEVCProfileMain10,
                MediaCodecInfo.CodecProfileLevel.HEVCMainTierLevel51,
            )
        }
        r.setVideoSize(size.width, size.height)
        r.setVideoFrameRate(fps)
        // High-detail HEVC bitrate: ~23 Mbps (1080p30), ~40 Mbps (1080p60), ~68 Mbps (2K60),
        // preserving fine outdoor foliage & motion detail with zero compression macroblocking.
        val effectiveFps = if (fps >= 60) 52L else fps.toLong()
        val baseBitrate = (size.width.toLong() * size.height * effectiveFps * 3 / 8)
            .coerceIn(14_000_000L, 68_000_000L)
        val bitrate = if (hdr10Hlg) (baseBitrate * 112 / 100).coerceAtMost(76_000_000L) else baseBitrate
        r.setVideoEncodingBitRate(bitrate.toInt())
        if (withAudio) {
            r.setAudioEncoder(MediaRecorder.AudioEncoder.AAC)
            r.setAudioEncodingBitRate(192_000)
            r.setAudioSamplingRate(48_000)
            r.setAudioChannels(2)
        }
        r.setInputSurface(surface)
        return r
    }

    // Ownership of the returned ParcelFileDescriptor transfers to start() / stop(), which always closes it.
    @SuppressLint("Recycle")
    private fun createEntry(): Pair<Uri, ParcelFileDescriptor> {
        val base = "ZEM_" + SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        lastBaseName = base
        val name = "$base.mp4"
        val values = ContentValues().apply {
            put(MediaStore.Video.Media.DISPLAY_NAME, name)
            put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                put(MediaStore.Video.Media.RELATIVE_PATH, "${Environment.DIRECTORY_MOVIES}/$ALBUM")
                put(MediaStore.Video.Media.IS_PENDING, 1)
            } else {
                val dir = File(
                    Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_MOVIES), ALBUM
                ).apply { mkdirs() }
                @Suppress("DEPRECATION")
                put(MediaStore.Video.Media.DATA, File(dir, name).absolutePath)
            }
        }
        val resolver = context.contentResolver
        val uri = resolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values)
            ?: error("MediaStore insert gagal")
        val pfd = resolver.openFileDescriptor(uri, "w") ?: run {
            resolver.delete(uri, null, null)
            error("Tidak bisa membuka file video")
        }
        return uri to pfd
    }

    private companion object {
        const val TAG = "zeMaster"
        const val ALBUM = "zeMaster"
    }
}
