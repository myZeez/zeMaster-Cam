package com.zeez.zecam.camera

import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraMetadata
import android.util.Range

/** What the selected camera allows us to control manually, read from CameraCharacteristics. */
data class CameraCapabilities(
    val isoRange: Range<Int>?,
    val exposureRangeNs: Range<Long>?,
    val manualSensor: Boolean,
    val minFocusDiopters: Float,
    val focusCalibrated: Boolean,
    val whiteBalance: WhiteBalance?,
    /** Subset of OFF / FAST / HIGH_QUALITY the device reports, in that order. */
    val noiseReductionModes: IntArray,
    val edgeModes: IntArray,
    /** Auto-exposure compensation range, in [evStep] units. */
    val evRange: Range<Int>?,
    val evStep: Float,
) {
    val exposureCompensation: Boolean
        get() = evRange != null && evRange.upper > evRange.lower
    val manualExposure: Boolean
        get() = manualSensor && isoRange != null && exposureRangeNs != null

    val manualFocus: Boolean
        get() = manualSensor && minFocusDiopters > 0f

    val manualWhiteBalance: Boolean
        get() = whiteBalance != null

    companion object {
        fun from(chars: CameraCharacteristics): CameraCapabilities {
            val caps = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: IntArray(0)
            val manualSensor =
                CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR in caps
            val manualPostProcessing =
                CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_POST_PROCESSING in caps

            return CameraCapabilities(
                isoRange = chars.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE),
                exposureRangeNs = chars.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE),
                manualSensor = manualSensor,
                minFocusDiopters = chars.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f,
                focusCalibrated = chars.get(CameraCharacteristics.LENS_INFO_FOCUS_DISTANCE_CALIBRATION) !=
                    CameraMetadata.LENS_INFO_FOCUS_DISTANCE_CALIBRATION_UNCALIBRATED,
                whiteBalance = if (manualPostProcessing) WhiteBalance.from(chars) else null,
                noiseReductionModes = supported(
                    chars.get(CameraCharacteristics.NOISE_REDUCTION_AVAILABLE_NOISE_REDUCTION_MODES),
                    CameraMetadata.NOISE_REDUCTION_MODE_OFF,
                    CameraMetadata.NOISE_REDUCTION_MODE_FAST,
                    CameraMetadata.NOISE_REDUCTION_MODE_HIGH_QUALITY,
                ),
                edgeModes = supported(
                    chars.get(CameraCharacteristics.EDGE_AVAILABLE_EDGE_MODES),
                    CameraMetadata.EDGE_MODE_OFF,
                    CameraMetadata.EDGE_MODE_FAST,
                    CameraMetadata.EDGE_MODE_HIGH_QUALITY,
                ),
                evRange = chars.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE),
                evStep = chars.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP)?.toFloat() ?: 0f,
            )
        }

        private fun supported(available: IntArray?, vararg wanted: Int): IntArray =
            wanted.filter { available?.contains(it) == true }.toIntArray()
    }
}
