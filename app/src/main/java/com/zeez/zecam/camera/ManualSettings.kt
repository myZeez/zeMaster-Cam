package com.zeez.zecam.camera

import android.hardware.camera2.CameraMetadata

/**
 * User-chosen capture parameters. ISO and shutter share one auto flag because
 * Camera2 can only turn auto-exposure off for both at once.
 */
data class ManualSettings(
    val exposureAuto: Boolean = true,
    val iso: Int = 100,
    val exposureNs: Long = 16_666_667L,
    /** Auto-exposure compensation, in the camera's compensation steps (1/6 EV here). */
    val evSteps: Int = 0,
    val focusAuto: Boolean = true,
    val focusDiopters: Float = 0f,
    val wbAuto: Boolean = true,
    val wbKelvin: Int = 5500,
    val noiseReductionMode: Int = NR_AUTO,
    val edgeMode: Int = CameraMetadata.EDGE_MODE_HIGH_QUALITY,
) {
    companion object {
        /** Not a Camera2 value: pick OFF/FAST/HQ from the metered ISO. */
        const val NR_AUTO = -1
    }
}
