package com.zeez.zecam.gl

import android.content.Context
import android.os.Build
import android.os.PerformanceHintManager
import android.os.Process
import android.util.Log

/**
 * Android Dynamic Performance Framework (ADPF) CPU/GPU scheduler hint session for Android 12–17+
 * and Xiaomi HyperOS 4 (`PowerHAL` / `migov` `uclamp_min`).
 *
 * Pins the OpenGL 60fps render thread and Camera2 callback thread to a real-time frame deadline
 * so HyperOS 4 never downclocks Cortex-X4/A720 or Immortalis-G925 into frequency-drop valleys
 * between lightweight single-pass OES frames.
 */
class AdpfHintController(
    context: Context?,
    private val targetFps: Int,
    private val extraTid: Int = -1,
) {
    private var session: PerformanceHintManager.Session? = null
    private var targetWorkNs: Long = 0L

    /** Must be called on the GL render thread so [Process.myTid] captures its exact kernel TID. */
    fun startOnRenderThread(context: Context?) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S || context == null) return
        runCatching {
            val phm = context.getSystemService(PerformanceHintManager::class.java) ?: return
            val rateNs = phm.preferredUpdateRateNanos
            if (rateNs <= 0L) return
            val glTid = Process.myTid()
            val tids = if (extraTid > 0 && extraTid != glTid) {
                intArrayOf(glTid, extraTid)
            } else {
                intArrayOf(glTid)
            }
            // Give PowerHAL an 82% frame-interval work budget (~13.6 ms at 60fps, ~27.3 ms at 30fps)
            // so CPU/GPU clocks maintain headroom before VSync / encoder deadlines.
            val frameNs = 1_000_000_000L / targetFps.coerceAtLeast(24)
            targetWorkNs = (frameNs * 82L) / 100L
            session = phm.createHintSession(tids, targetWorkNs)
            Log.d(
                TAG,
                "ADPF HintSession active: tids=${tids.contentToString()}, target=${targetWorkNs / 1_000_000.0}ms (${targetFps}fps)",
            )
        }.onFailure {
            Log.w(TAG, "ADPF HintSession unavailable", it)
        }
    }

    /** Reports actual per-frame render work duration (nanoseconds) to Android 17 / HyperOS 4 PowerHAL. */
    fun reportWorkDuration(actualWorkNs: Long) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) return
        val s = session ?: return
        if (actualWorkNs in 50_000L..250_000_000L) {
            runCatching { s.reportActualWorkDuration(actualWorkNs) }
        }
    }

    fun release() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) return
        runCatching { session?.close() }
        session = null
    }

    private companion object {
        const val TAG = "zeMaster"
    }
}
