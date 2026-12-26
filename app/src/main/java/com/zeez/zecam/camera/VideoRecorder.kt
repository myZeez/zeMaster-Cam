package com.zeez.zecam.camera

import android.annotation.SuppressLint
import android.content.ContentValues
import android.content.Context
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import android.media.MediaRecorder
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.os.ParcelFileDescriptor
import android.os.Process
import android.provider.MediaStore
import android.util.Log
import android.util.Size
import android.view.Surface
import java.io.File
import java.nio.ByteBuffer
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Records HEVC video + 48 kHz AAC audio from a persistent input surface via
 * `MediaCodec` + `MediaMuxer` + `AudioRecord`.
 *
 * The persistent [surface] outlives individual recordings so the camera session can include it
 * once and start/stop cleanly without rebuilding the session. Using `AudioRecord` + `MediaCodec`
 * exposes raw 48 kHz PCM buffers on a dedicated `URGENT_AUDIO` thread so real-time DSP
 * enhancement ([audioProcessor]) runs with <15 ms latency and zero impact on 2K 60fps video.
 */
class VideoRecorder(
    private val context: Context,
    val size: Size,
    val fps: Int = 30,
    val hdr10Hlg: Boolean = false,
) {

    /**
     * Optional in-place real-time PCM audio hook invoked on the `URGENT_AUDIO` thread for every
     * captured audio chunk before AAC encoding.
     */
    @Volatile
    var audioProcessor: ((pcm: ShortArray, samplesRead: Int, sampleRate: Int, channels: Int) -> Unit)? = null

    val surface: Surface = MediaCodec.createPersistentInputSurface()

    @Volatile
    private var activeSession: Session? = null
    var lastBaseName: String? = null
        private set

    val isRecording: Boolean
        get() = activeSession != null

    init {
        // Configure a temporary encoder once on the persistent surface so the BufferQueue has
        // the exact video dimensions before the camera session attaches to it.
        var initCodec: MediaCodec? = null
        try {
            initCodec = createVideoEncoder()
            initCodec.setInputSurface(surface)
        } finally {
            runCatching { initCodec?.release() }
        }
    }

    fun start(orientationHint: Int, withAudio: Boolean) {
        check(activeSession == null) { "Sudah merekam" }
        val (uri, pfd) = createEntry()
        try {
            val session = Session(uri, pfd, orientationHint, withAudio)
            session.start()
            activeSession = session
        } catch (e: Exception) {
            runCatching { pfd.close() }
            runCatching { context.contentResolver.delete(uri, null, null) }
            throw e
        }
    }

    /** Stops and publishes the recording; returns null if it was too short to contain a frame. */
    fun stop(): Uri? {
        val session = activeSession ?: return null
        activeSession = null

        val ok = try {
            session.stopAndRelease()
        } catch (e: Exception) {
            Log.w(TAG, "Gagal menghentikan rekaman", e)
            false
        }

        val resolver = context.contentResolver
        if (!ok) {
            runCatching { resolver.delete(session.uri, null, null) }
            return null
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            resolver.update(
                session.uri,
                ContentValues().apply { put(MediaStore.Video.Media.IS_PENDING, 0) },
                null,
                null,
            )
        }
        return session.uri
    }

    fun release() {
        if (isRecording) stop()
        surface.release()
    }

    private fun createVideoEncoder(): MediaCodec {
        val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_HEVC, size.width, size.height).apply {
            setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
            setInteger(MediaFormat.KEY_BIT_RATE, computeVideoBitrate())
            setInteger(MediaFormat.KEY_FRAME_RATE, fps)
            setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
            setInteger(MediaFormat.KEY_OPERATING_RATE, fps)
            setInteger(MediaFormat.KEY_PRIORITY, 0) // real-time
            if (hdr10Hlg && Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                setInteger(MediaFormat.KEY_PROFILE, MediaCodecInfo.CodecProfileLevel.HEVCProfileMain10)
                setInteger(MediaFormat.KEY_LEVEL, MediaCodecInfo.CodecProfileLevel.HEVCMainTierLevel51)
                setInteger(MediaFormat.KEY_COLOR_STANDARD, MediaFormat.COLOR_STANDARD_BT2020)
                setInteger(MediaFormat.KEY_COLOR_TRANSFER, MediaFormat.COLOR_TRANSFER_HLG)
                setInteger(MediaFormat.KEY_COLOR_RANGE, MediaFormat.COLOR_RANGE_LIMITED)
            }
        }
        val codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_HEVC)
        try {
            codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
        } catch (e: Exception) {
            // Fallback without optional operating-rate/profile hints on stricter codecs.
            Log.w(TAG, "Retrying HEVC encoder with base format", e)
            val fallback = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_HEVC, size.width, size.height).apply {
                setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
                setInteger(MediaFormat.KEY_BIT_RATE, computeVideoBitrate())
                setInteger(MediaFormat.KEY_FRAME_RATE, fps)
                setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
            }
            codec.reset()
            codec.configure(fallback, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
        }
        return codec
    }

    private fun computeVideoBitrate(): Int {
        // High-detail HEVC bitrate: ~23 Mbps (1080p30), ~40 Mbps (1080p60), ~68 Mbps (2K60),
        // preserving fine outdoor foliage & motion detail with zero compression macroblocking.
        val effectiveFps = if (fps >= 60) 52L else fps.toLong()
        val baseBitrate = (size.width.toLong() * size.height * effectiveFps * 3 / 8)
            .coerceIn(14_000_000L, 68_000_000L)
        val bitrate = if (hdr10Hlg) (baseBitrate * 112 / 100).coerceAtMost(76_000_000L) else baseBitrate
        return bitrate.toInt()
    }

    private class PendingSample(
        val isVideo: Boolean,
        val data: ByteArray,
        val ptsUs: Long,
        val flags: Int,
    )

    private inner class Session(
        val uri: Uri,
        private val pfd: ParcelFileDescriptor,
        orientationHint: Int,
        wantAudio: Boolean,
    ) {
        private val muxerLock = Any()
        private val muxer = MediaMuxer(pfd.fileDescriptor, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4).apply {
            setOrientationHint(orientationHint)
        }
        private val videoEncoder: MediaCodec = createVideoEncoder().apply {
            setInputSurface(surface)
        }

        private var audioRecord: AudioRecord? = null
        private var audioEncoder: MediaCodec? = null
        private var audioChannels = 2
        private var audioActive = false

        private var videoTrackIndex = -1
        private var audioTrackIndex = -1
        private var muxerStarted = false
        private val pendingSamples = ArrayList<PendingSample>(16)

        private val stopping = AtomicBoolean(false)
        @Volatile private var firstVideoSeen = false
        @Volatile private var videoFramesWritten = 0
        @Volatile private var audioFramesWritten = 0

        private var videoDrainThread: Thread? = null
        private var audioCaptureThread: Thread? = null
        private var audioDrainThread: Thread? = null

        init {
            if (wantAudio) {
                initAudioPipeline()
            }
        }

        @SuppressLint("MissingPermission")
        private fun initAudioPipeline() {
            val channelConfigs = listOf(
                AudioFormat.CHANNEL_IN_STEREO to 2,
                AudioFormat.CHANNEL_IN_MONO to 1,
            )
            var record: AudioRecord? = null
            var chosenChannels = 2
            for ((cfg, chCount) in channelConfigs) {
                val minBuf = AudioRecord.getMinBufferSize(
                    AUDIO_SAMPLE_RATE,
                    cfg,
                    AudioFormat.ENCODING_PCM_16BIT,
                )
                if (minBuf <= 0) continue
                val bufBytes = maxOf(minBuf * 4, AUDIO_CHUNK_FRAMES * chCount * 2 * 4)
                val candidate = runCatching {
                    AudioRecord(
                        MediaRecorder.AudioSource.CAMCORDER,
                        AUDIO_SAMPLE_RATE,
                        cfg,
                        AudioFormat.ENCODING_PCM_16BIT,
                        bufBytes,
                    )
                }.getOrNull()
                if (candidate != null && candidate.state == AudioRecord.STATE_INITIALIZED) {
                    record = candidate
                    chosenChannels = chCount
                    break
                } else {
                    runCatching { candidate?.release() }
                }
            }
            if (record == null) {
                Log.w(TAG, "AudioRecord gagal diinisialisasi; merekam video tanpa audio")
                return
            }
            try {
                val format = MediaFormat.createAudioFormat(
                    MediaFormat.MIMETYPE_AUDIO_AAC,
                    AUDIO_SAMPLE_RATE,
                    chosenChannels,
                ).apply {
                    setInteger(MediaFormat.KEY_AAC_PROFILE, MediaCodecInfo.CodecProfileLevel.AACObjectLC)
                    setInteger(MediaFormat.KEY_BIT_RATE, AUDIO_BITRATE)
                    setInteger(MediaFormat.KEY_MAX_INPUT_SIZE, AUDIO_CHUNK_FRAMES * chosenChannels * 2 * 2)
                }
                val enc = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_AUDIO_AAC)
                enc.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
                audioRecord = record
                audioEncoder = enc
                audioChannels = chosenChannels
                audioActive = true
            } catch (e: Exception) {
                Log.w(TAG, "AAC encoder gagal diinisialisasi; merekam video tanpa audio", e)
                runCatching { record.release() }
            }
        }

        fun start() {
            videoEncoder.start()
            if (audioActive) {
                audioEncoder?.start()
                audioRecord?.startRecording()
            }

            videoDrainThread = Thread(::drainVideoLoop, "ZeVideoDrain").apply {
                priority = Thread.MAX_PRIORITY - 1
                start()
            }
            if (audioActive) {
                audioDrainThread = Thread(::drainAudioLoop, "ZeAudioDrain").apply {
                    priority = Thread.NORM_PRIORITY + 1
                    start()
                }
                audioCaptureThread = Thread(::captureAudioLoop, "ZeAudioCap").apply {
                    priority = Thread.MAX_PRIORITY
                    start()
                }
            }
        }

        fun stopAndRelease(): Boolean {
            stopping.set(true)
            runCatching { videoEncoder.signalEndOfInputStream() }
            runCatching { audioRecord?.stop() }

            runCatching { audioCaptureThread?.join(2500L) }
            runCatching { videoDrainThread?.join(3000L) }
            runCatching { audioDrainThread?.join(2500L) }

            runCatching { audioRecord?.release() }
            audioRecord = null
            runCatching { videoEncoder.stop() }
            runCatching { videoEncoder.release() }
            runCatching { audioEncoder?.stop() }
            runCatching { audioEncoder?.release() }
            audioEncoder = null

            var muxOk = false
            synchronized(muxerLock) {
                if (muxerStarted) {
                    muxOk = runCatching {
                        muxer.stop()
                        videoFramesWritten > 0
                    }.onFailure {
                        Log.w(TAG, "MediaMuxer stop gagal", it)
                    }.getOrDefault(false)
                }
                runCatching { muxer.release() }
            }
            runCatching { pfd.close() }
            Log.d(
                TAG,
                "Rekaman selesai: ok=$muxOk, videoFrames=$videoFramesWritten, audioFrames=$audioFramesWritten (${size.width}x${size.height}@${fps}fps)",
            )
            return muxOk
        }

        private fun drainVideoLoop() {
            Process.setThreadPriority(Process.THREAD_PRIORITY_DISPLAY)
            val info = MediaCodec.BufferInfo()
            var firstRawPtsUs = Long.MIN_VALUE
            var lastMuxPtsUs = -1L
            while (true) {
                val outIdx = try {
                    videoEncoder.dequeueOutputBuffer(info, DRAIN_TIMEOUT_US)
                } catch (e: Exception) {
                    Log.w(TAG, "Video dequeueOutputBuffer error", e)
                    break
                }
                when {
                    outIdx == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                        if (stopping.get()) {
                            // Continue briefly until EOS flag arrives or encoder stops producing.
                            continue
                        }
                    }
                    outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        onTrackFormatChanged(isVideo = true, format = videoEncoder.outputFormat)
                    }
                    outIdx >= 0 -> {
                        val buf = videoEncoder.getOutputBuffer(outIdx)
                        val isConfig = (info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0
                        val isEos = (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0
                        if (buf != null && info.size > 0 && !isConfig) {
                            if (firstRawPtsUs == Long.MIN_VALUE) {
                                firstRawPtsUs = info.presentationTimeUs
                                firstVideoSeen = true
                            }
                            val rawRelUs = (info.presentationTimeUs - firstRawPtsUs).coerceAtLeast(0L)
                            val ptsUs = if (lastMuxPtsUs < 0L) rawRelUs else maxOf(rawRelUs, lastMuxPtsUs + 1L)
                            lastMuxPtsUs = ptsUs
                            buf.position(info.offset)
                            buf.limit(info.offset + info.size)
                            writeSample(isVideo = true, buf = buf, ptsUs = ptsUs, flags = info.flags)
                            videoFramesWritten++
                        }
                        videoEncoder.releaseOutputBuffer(outIdx, false)
                        if (isEos) break
                    }
                }
            }
        }

        private fun captureAudioLoop() {
            Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO)
            val record = audioRecord ?: return
            val enc = audioEncoder ?: return
            val channels = audioChannels
            val chunkSamples = AUDIO_CHUNK_FRAMES * channels
            val pcm = ShortArray(chunkSamples)
            var totalFramesFed = 0L
            var eosSent = false

            while (!stopping.get()) {
                val read = record.read(pcm, 0, chunkSamples, AudioRecord.READ_BLOCKING)
                if (read <= 0) {
                    if (stopping.get()) break
                    continue
                }
                // Wait for the first encoded video frame so audio t=0 aligns tightly with video t=0.
                if (!firstVideoSeen) continue

                audioProcessor?.invoke(pcm, read, AUDIO_SAMPLE_RATE, channels)

                val byteCount = read * 2
                var offsetSamples = 0
                while (offsetSamples < read && !stopping.get()) {
                    val inIdx = try {
                        enc.dequeueInputBuffer(AUDIO_INPUT_TIMEOUT_US)
                    } catch (e: Exception) {
                        Log.w(TAG, "Audio dequeueInputBuffer error", e)
                        return
                    }
                    if (inIdx < 0) continue
                    val inBuf = enc.getInputBuffer(inIdx) ?: continue
                    inBuf.clear()
                    val maxSamples = minOf(read - offsetSamples, inBuf.remaining() / 2)
                    val ptsUs = (totalFramesFed * 1_000_000L) / AUDIO_SAMPLE_RATE
                    for (i in 0 until maxSamples) {
                        val s = pcm[offsetSamples + i].toInt()
                        inBuf.put((s and 0xFF).toByte())
                        inBuf.put(((s shr 8) and 0xFF).toByte())
                    }
                    val framesThisChunk = maxSamples / channels
                    totalFramesFed += framesThisChunk
                    offsetSamples += maxSamples
                    try {
                        enc.queueInputBuffer(inIdx, 0, maxSamples * 2, ptsUs, 0)
                    } catch (e: Exception) {
                        Log.w(TAG, "Audio queueInputBuffer error", e)
                        return
                    }
                }
                if (byteCount == 0) continue
            }

            // Signal clean End-Of-Stream to the AAC encoder.
            var attempts = 0
            while (!eosSent && attempts++ < 25) {
                val inIdx = runCatching { enc.dequeueInputBuffer(AUDIO_INPUT_TIMEOUT_US) }.getOrDefault(-1)
                if (inIdx >= 0) {
                    val ptsUs = (totalFramesFed * 1_000_000L) / AUDIO_SAMPLE_RATE
                    runCatching {
                        enc.queueInputBuffer(inIdx, 0, 0, ptsUs, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                    }
                    eosSent = true
                }
            }
        }

        private fun drainAudioLoop() {
            Process.setThreadPriority(Process.THREAD_PRIORITY_AUDIO)
            val enc = audioEncoder ?: return
            val info = MediaCodec.BufferInfo()
            var lastMuxPtsUs = -1L
            while (true) {
                val outIdx = try {
                    enc.dequeueOutputBuffer(info, DRAIN_TIMEOUT_US)
                } catch (e: Exception) {
                    Log.w(TAG, "Audio dequeueOutputBuffer error", e)
                    break
                }
                when {
                    outIdx == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                        if (stopping.get() && !firstVideoSeen) break
                    }
                    outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        onTrackFormatChanged(isVideo = false, format = enc.outputFormat)
                    }
                    outIdx >= 0 -> {
                        val buf = enc.getOutputBuffer(outIdx)
                        val isConfig = (info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0
                        val isEos = (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0
                        if (buf != null && info.size > 0 && !isConfig) {
                            val rawPts = info.presentationTimeUs.coerceAtLeast(0L)
                            val ptsUs = if (lastMuxPtsUs < 0L) rawPts else maxOf(rawPts, lastMuxPtsUs + 1L)
                            lastMuxPtsUs = ptsUs
                            buf.position(info.offset)
                            buf.limit(info.offset + info.size)
                            writeSample(isVideo = false, buf = buf, ptsUs = ptsUs, flags = info.flags)
                            audioFramesWritten++
                        }
                        enc.releaseOutputBuffer(outIdx, false)
                        if (isEos) break
                    }
                }
            }
        }

        private fun onTrackFormatChanged(isVideo: Boolean, format: MediaFormat) {
            synchronized(muxerLock) {
                if (muxerStarted) return
                if (isVideo && videoTrackIndex < 0) {
                    videoTrackIndex = muxer.addTrack(format)
                } else if (!isVideo && audioTrackIndex < 0) {
                    audioTrackIndex = muxer.addTrack(format)
                }
                if (videoTrackIndex >= 0 && (!audioActive || audioTrackIndex >= 0)) {
                    muxer.start()
                    muxerStarted = true
                    if (pendingSamples.isNotEmpty()) {
                        val tmpInfo = MediaCodec.BufferInfo()
                        for (sample in pendingSamples) {
                            val track = if (sample.isVideo) videoTrackIndex else audioTrackIndex
                            if (track < 0) continue
                            val bb = ByteBuffer.wrap(sample.data)
                            tmpInfo.set(0, sample.data.size, sample.ptsUs, sample.flags)
                            muxer.writeSampleData(track, bb, tmpInfo)
                        }
                        pendingSamples.clear()
                    }
                }
            }
        }

        private fun writeSample(isVideo: Boolean, buf: ByteBuffer, ptsUs: Long, flags: Int) {
            synchronized(muxerLock) {
                if (!muxerStarted) {
                    // Buffer initial IDR keyframe / audio packet while the companion track emits its format.
                    if (pendingSamples.size < MAX_PENDING_SAMPLES) {
                        val copy = ByteArray(buf.remaining())
                        buf.get(copy)
                        pendingSamples.add(PendingSample(isVideo, copy, ptsUs, flags))
                    }
                    return
                }
                val track = if (isVideo) videoTrackIndex else audioTrackIndex
                if (track < 0) return
                val info = MediaCodec.BufferInfo().apply {
                    set(buf.position(), buf.remaining(), ptsUs, flags)
                }
                muxer.writeSampleData(track, buf, info)
            }
        }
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
        const val AUDIO_SAMPLE_RATE = 48_000
        const val AUDIO_BITRATE = 192_000
        // 512 stereo frames = 10.67 ms per DSP chunk (ultra-low latency & clean FFT/biquad cadence).
        const val AUDIO_CHUNK_FRAMES = 512
        const val DRAIN_TIMEOUT_US = 10_000L
        const val AUDIO_INPUT_TIMEOUT_US = 10_000L
        const val MAX_PENDING_SAMPLES = 48
    }
}
