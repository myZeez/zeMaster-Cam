package com.zeez.zecam.ui

import android.hardware.camera2.CameraMetadata
import android.util.Range
import com.zeez.zecam.camera.ManualSettings
import java.util.Locale
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.roundToInt

/** Discrete, photographer-friendly slider steps (1/3-stop ISO and shutter values). */
object ControlScales {

    private val ISO_STOPS = intArrayOf(
        25, 32, 40, 50, 64, 80, 100, 125, 160, 200, 250, 320, 400, 500, 640, 800, 1000,
        1250, 1600, 2000, 2500, 3200, 4000, 5000, 6400, 8000, 10000, 12800, 16000,
        20000, 25600, 32000, 40000, 51200,
    )

    private val SHUTTER_STOPS_S = doubleArrayOf(
        1 / 16000.0, 1 / 12800.0, 1 / 10000.0, 1 / 8000.0, 1 / 6400.0, 1 / 5000.0,
        1 / 4000.0, 1 / 3200.0, 1 / 2500.0, 1 / 2000.0, 1 / 1600.0, 1 / 1250.0,
        1 / 1000.0, 1 / 800.0, 1 / 640.0, 1 / 500.0, 1 / 400.0, 1 / 320.0, 1 / 250.0,
        1 / 200.0, 1 / 160.0, 1 / 125.0, 1 / 100.0, 1 / 80.0, 1 / 60.0, 1 / 50.0,
        1 / 40.0, 1 / 30.0, 1 / 25.0, 1 / 20.0, 1 / 15.0, 1 / 13.0, 1 / 10.0, 1 / 8.0,
        1 / 6.0, 1 / 5.0, 1 / 4.0, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0, 2.5,
        3.2, 4.0, 5.0, 6.0, 8.0, 10.0, 13.0, 15.0, 20.0, 25.0, 30.0,
    )

    const val KELVIN_STEP = 100
    const val FOCUS_STEPS = 100

    fun isoSteps(range: Range<Int>): IntArray =
        (ISO_STOPS.filter { it in range } + range.lower + range.upper).distinct().sorted().toIntArray()

    fun shutterSteps(range: Range<Long>): LongArray =
        (SHUTTER_STOPS_S.map { (it * 1e9).toLong() }.filter { it in range } + range.lower + range.upper)
            .distinct().sorted().toLongArray()

    fun nearestIndex(steps: IntArray, value: Int): Int =
        steps.indices.minBy { abs(ln(steps[it].toDouble()) - ln(value.toDouble())) }

    fun nearestIndex(steps: LongArray, value: Long): Int =
        steps.indices.minBy { abs(ln(steps[it].toDouble()) - ln(value.toDouble())) }

    fun formatShutter(ns: Long): String {
        val seconds = ns / 1e9
        if (seconds >= 0.3) {
            val text = String.format(Locale.US, if (seconds >= 10) "%.0f" else "%.1f", seconds)
            return text.removeSuffix(".0") + "s"
        }
        return "1/" + (1 / seconds).roundToInt()
    }

    /** NOISE_REDUCTION_MODE_* and EDGE_MODE_* share the values OFF=0, FAST=1, HIGH_QUALITY=2. */
    fun formatEv(ev: Float): String = when {
        abs(ev) < 0.05f -> "0"
        else -> String.format(Locale.US, "%+.1f", ev)
    }

    fun formatProcessingMode(mode: Int): String = when (mode) {
        ManualSettings.NR_AUTO -> "Auto"
        CameraMetadata.NOISE_REDUCTION_MODE_OFF -> "Off"
        CameraMetadata.NOISE_REDUCTION_MODE_FAST -> "Fast"
        CameraMetadata.NOISE_REDUCTION_MODE_HIGH_QUALITY -> "HQ"
        else -> mode.toString()
    }

    fun formatFocus(diopters: Float, calibrated: Boolean): String = when {
        diopters <= 0.001f -> "∞"
        !calibrated -> String.format(Locale.US, "%.1fD", diopters)
        diopters >= 1f -> "${(100 / diopters).roundToInt()}cm"
        else -> String.format(Locale.US, "%.1fm", 1 / diopters)
    }
}
