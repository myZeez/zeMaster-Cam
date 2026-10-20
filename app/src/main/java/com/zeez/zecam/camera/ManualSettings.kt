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
    val focusAuto: Boolean = true,
    val focusDiopters: Float = 0f,
    val wbAuto: Boolean = true,
    val wbKelvin: Int = 5500,
    val noiseReductionMode: Int = CameraMetadata.NOISE_REDUCTION_MODE_HIGH_QUALITY,
    val edgeMode: Int = CameraMetadata.EDGE_MODE_HIGH_QUALITY,
)
