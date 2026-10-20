package com.zeez.zecam.hdr

import android.os.SystemClock

/** Collects "stage Nms" timings for one processing run's log line. */
internal class StageClock {
    private var last = SystemClock.elapsedRealtime()
    private val stages = StringBuilder()

    fun mark(name: String) {
        val now = SystemClock.elapsedRealtime()
        stages.append(name).append(' ').append(now - last).append("ms ")
        last = now
    }

    override fun toString() = stages.toString().trim()
}
