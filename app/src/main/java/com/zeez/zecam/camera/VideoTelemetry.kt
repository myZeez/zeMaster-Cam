package com.zeez.zecam.camera

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Typeface
import android.os.Process
import android.os.SystemClock
import android.util.Log
import java.io.BufferedWriter
import java.io.File
import java.io.FileWriter
import java.util.Locale
import java.util.concurrent.Executors

/**
 * Real-time video telemetry for HDR / WB / exposure tuning:
 *  - Collects live Camera2 metadata (ISO, shutter, WB Kelvin, RGB gains, VHDR/AINR state)
 *    and GPU dynamic-range stats (mean luma, shadow/highlight percentiles, clip/crush %).
 *  - Renders a compact translucent HUD strip that [DualZoomPipeline] burns into the recorded
 *    video so lighting/WB behaviour is visible frame-by-frame.
 *  - Optionally writes a per-frame CSV log alongside each recording for offline analysis.
 */
class VideoTelemetry {

    @Volatile var iso: Int = 0
    @Volatile var exposureNs: Long = 0L
    @Volatile var focusDiopters: Float = 0.5f
    @Volatile var evPull: Float = 0f
    @Volatile var kelvin: Int = 0
    @Volatile var rGain: Float = 1f
    @Volatile var gGain: Float = 1f
    @Volatile var bGain: Float = 1f
    @Volatile var zoom: Float = 1f
    @Volatile var activeLens: String = "1x"
    @Volatile var vhdrRequested: Boolean = false
    @Volatile var vhdrResult: Int = 0
    @Volatile var ainrRequested: Boolean = false
    @Volatile var gpuHdrNr: Boolean = false
    @Volatile var faceCount: Int = 0
    @Volatile var eisTag: String = "OFF"
    @Volatile var targetFps: Int = 30

    // GPU dynamic-range stats (updated asynchronously from 96x160 readback).
    @Volatile var lumaMeanPct: Float = 0f
    @Volatile var p05Pct: Float = 0f
    @Volatile var p95Pct: Float = 0f
    @Volatile var clipPct: Float = 0f
    @Volatile var crushPct: Float = 0f
    @Volatile var shadowLift: Float = 0f
    @Volatile var hiCompress: Float = 0f
    @Volatile var frameDeltaMs: Float = 33.3f

    @Volatile private var activeRecording = false
    private var writer: BufferedWriter? = null
    private var recordStartMs = 0L
    private var lastFrameMs = 0L
    private val csvRow = StringBuilder(192)
    // Dedicated low-priority background IO thread so FUSE / sdcardfs 8KB flushes NEVER stall the 60fps GL thread.
    private val ioExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "VideoTelemetryIO").apply {
            isDaemon = true
            priority = Thread.MIN_PRIORITY
        }
    }

    private val bgPaint = Paint().apply {
        color = Color.argb(150, 0, 0, 0)
        style = Paint.Style.FILL
    }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 20f
        typeface = Typeface.MONOSPACE
        setShadowLayer(2f, 1f, 1f, Color.BLACK)
    }
    private val accentPaint = Paint(textPaint).apply {
        color = Color.rgb(255, 205, 60)
    }

    fun startCsv(dir: File, baseName: String) {
        stopCsv()
        val startNow = SystemClock.elapsedRealtime()
        recordStartMs = startNow
        lastFrameMs = startNow
        activeRecording = true
        ioExecutor.execute {
            Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND)
            runCatching {
                dir.mkdirs()
                val file = File(dir, "${baseName}_meta.csv")
                val bw = BufferedWriter(FileWriter(file), 32 * 1024)
                bw.write("t_ms,dt_ms,fps,eis,zoom,lens,iso,shutter_ms,ev_pull,kelvin,r_gain,g_gain,b_gain,luma_pct,p05_pct,p95_pct,clip_pct,crush_pct,shd_lift,hi_comp,faces,vhdr_req,vhdr_res,ainr_req,gpu_hdr_nr\n")
                writer = bw
                Log.d(TAG, "Telemetry CSV started: ${file.absolutePath}")
            }.onFailure { Log.w(TAG, "Telemetry CSV start failed", it) }
        }
    }

    /** Lock-free, zero-disk-I/O per-frame telemetry capture (called solely from the GL render thread). */
    fun logFrame() {
        if (!activeRecording) return
        val now = SystemClock.elapsedRealtime()
        val dt = (now - lastFrameMs).coerceAtLeast(0L)
        lastFrameMs = now
        frameDeltaMs = dt.toFloat()
        val t = now - recordStartMs
        val shutterMs = exposureNs / 1_000_000f
        val sb = csvRow
        sb.setLength(0)
        sb.append(t).append(',').append(dt).append(',').append(targetFps).append(',')
            .append(eisTag).append(',')
        appendFixed2(sb, zoom).append(',').append(activeLens).append(',')
            .append(iso).append(',')
        appendFixed2(sb, shutterMs).append(',')
        appendFixed2(sb, evPull).append(',').append(kelvin).append(',')
        appendFixed3(sb, rGain).append(',')
        appendFixed3(sb, gGain).append(',')
        appendFixed3(sb, bGain).append(',')
        appendFixed1(sb, lumaMeanPct).append(',')
        appendFixed1(sb, p05Pct).append(',')
        appendFixed1(sb, p95Pct).append(',')
        appendFixed2(sb, clipPct).append(',')
        appendFixed2(sb, crushPct).append(',')
        appendFixed3(sb, shadowLift).append(',')
        appendFixed3(sb, hiCompress).append(',')
            .append(faceCount).append(',')
            .append(if (vhdrRequested) 1 else 0).append(',')
            .append(vhdrResult).append(',')
            .append(if (ainrRequested) 1 else 0).append(',')
            .append(if (gpuHdrNr) 1 else 0).append('\n')
        val line = sb.toString()
        ioExecutor.execute {
            runCatching { writer?.write(line) }
        }
    }

    private fun appendFixed1(sb: StringBuilder, v: Float): StringBuilder {
        val scaled = kotlin.math.round(v * 10f).toInt()
        if (scaled < 0) sb.append('-')
        val a = kotlin.math.abs(scaled)
        return sb.append(a / 10).append('.').append(a % 10)
    }

    private fun appendFixed2(sb: StringBuilder, v: Float): StringBuilder {
        val scaled = kotlin.math.round(v * 100f).toInt()
        if (scaled < 0) sb.append('-')
        val a = kotlin.math.abs(scaled)
        sb.append(a / 100).append('.')
        val rem = a % 100
        if (rem < 10) sb.append('0')
        return sb.append(rem)
    }

    private fun appendFixed3(sb: StringBuilder, v: Float): StringBuilder {
        val scaled = kotlin.math.round(v * 1000f).toInt()
        if (scaled < 0) sb.append('-')
        val a = kotlin.math.abs(scaled)
        sb.append(a / 1000).append('.')
        val rem = a % 1000
        if (rem < 100) sb.append('0')
        if (rem < 10) sb.append('0')
        return sb.append(rem)
    }

    fun stopCsv() {
        activeRecording = false
        ioExecutor.execute {
            val bw = writer ?: return@execute
            writer = null
            runCatching {
                bw.flush()
                bw.close()
            }
        }
    }

    /** Draws the current 2-line telemetry HUD into [bitmap] (must be HUD_W x HUD_H ARGB_8888). */
    fun drawHud(bitmap: Bitmap) {
        val canvas = Canvas(bitmap)
        bitmap.eraseColor(Color.TRANSPARENT)
        canvas.drawRect(0f, 0f, bitmap.width.toFloat(), bitmap.height.toFloat(), bgPaint)

        val shutter = formatShutter(exposureNs)
        val line1 = String.format(
            Locale.US,
            "ISO %-4d %-6s EV%+.1f WB %4dK (R%.2f B%.2f) %.1fx",
            iso, shutter, evPull, kelvin, rGain, bGain, zoom,
        )
        val hdrTag = when {
            vhdrResult != 0 && gpuHdrNr -> "VHDR+GPU"
            gpuHdrNr -> "HDR"
            else -> "SDR"
        }
        val faceTag = if (faceCount > 0) " F:$faceCount" else ""
        val line2 = String.format(
            Locale.US,
            "L:%2.0f%% P05:%2.0f%% Clip:%4.1f%% | %dp %s EIS:%s%s",
            lumaMeanPct, p05Pct, clipPct, targetFps, hdrTag, eisTag, faceTag,
        )
        canvas.drawText(line1, 14f, 26f, textPaint)
        canvas.drawText(line2, 14f, 54f, if (gpuHdrNr || vhdrRequested) accentPaint else textPaint)
    }

    private fun formatShutter(ns: Long): String {
        if (ns <= 0L) return "--"
        val sec = ns / 1e9
        return if (sec >= 0.25) String.format(Locale.US, "%.2fs", sec)
        else "1/${(1.0 / sec).toInt()}"
    }

    companion object {
        private const val TAG = "zeMaster"
        const val HUD_W = 768
        const val HUD_H = 68
    }
}
