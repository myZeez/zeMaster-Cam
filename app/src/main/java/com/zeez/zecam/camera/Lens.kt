package com.zeez.zecam.camera

import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.os.Build
import java.util.Locale
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.roundToInt

/**
 * One selectable lens. Back lenses other than the main one are physical cameras behind the
 * logical back camera: they're opened through [cameraId] and streamed with [physicalId], so the
 * picture really comes from that lens instead of a digital crop of the main one.
 */
data class Lens(
    val key: String,
    val cameraId: String,
    val physicalId: String?,
    val front: Boolean,
    /** Field of view relative to the main back lens (0.6 = wider, 5 = tele). */
    val zoomFactor: Float,
    val equivalentFocalMm: Int,
) {
    val label: String
        get() = when {
            front -> "DEPAN"
            abs(zoomFactor - zoomFactor.roundToInt()) < 0.05f -> "${zoomFactor.roundToInt()}×"
            else -> String.format(Locale.US, "%.1f×", zoomFactor)
        }

    companion object {
        private const val FULL_FRAME_DIAGONAL_MM = 43.27
        private const val SAME_LENS_TOLERANCE = 0.15

        /** Main back lens first, then the other back lenses from widest to longest, then front. */
        fun discover(manager: CameraManager, profile: DeviceProfile = DeviceProfile.current): List<Lens> {
            val ids = manager.cameraIdList
            val backId = ids.firstOrNull { facing(manager, it) == CameraMetadata.LENS_FACING_BACK }
            val frontId = ids.firstOrNull { facing(manager, it) == CameraMetadata.LENS_FACING_FRONT }
            val lenses = mutableListOf<Lens>()

            if (backId != null) {
                val back = manager.getCameraCharacteristics(backId)
                val mainFocal = equivalentFocal(back)
                lenses += Lens("main", backId, null, false, 1f, mainFocal.roundToInt())

                // 1) Physical cameras behind a logical multi-camera (API 28+). Probe even if the
                //    vendor HAL omitted the LOGICAL_MULTI_CAMERA bit while still exposing physicalCameraIds.
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                    val physIds = runCatching { back.physicalCameraIds }.getOrDefault(emptySet())
                    physIds.forEach { physicalId ->
                        val chars = runCatching { manager.getCameraCharacteristics(physicalId) }.getOrNull() ?: return@forEach
                        val activeW = chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)?.width() ?: 0
                        if (profile.minAuxSensorWidth > 0 && activeW in 1 until profile.minAuxSensorWidth) return@forEach
                        val focal = equivalentFocal(chars)
                        if (focal <= 0.0 || mainFocal <= 0.0) return@forEach
                        val factor = focal / mainFocal
                        if (abs(factor - 1) > SAME_LENS_TOLERANCE &&
                            lenses.none { !it.front && abs(it.zoomFactor - factor) < SAME_LENS_TOLERANCE }
                        ) {
                            lenses += Lens("back_$physicalId", backId, physicalId, false, factor.toFloat(), focal.roundToInt())
                        }
                    }
                }
                // 2) Separate public or profile-probed auxiliary back camera IDs (e.g. Samsung,
                //    Redmi, Poco, Realme, Vivo where UW or Tele is camera "2"/"3"/"4").
                val candidates = (ids.filter { it != backId && it != frontId } + profile.extraBackCameraIds).distinct()
                for (candId in candidates) {
                    val chars = runCatching { manager.getCameraCharacteristics(candId) }.getOrNull() ?: continue
                    if (chars.get(CameraCharacteristics.LENS_FACING) != CameraMetadata.LENS_FACING_BACK) continue
                    val activeW = chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)?.width() ?: 0
                    if (profile.minAuxSensorWidth > 0 && activeW in 1 until profile.minAuxSensorWidth) continue
                    val focal = equivalentFocal(chars)
                    if (focal <= 0.0 || mainFocal <= 0.0) continue
                    val factor = focal / mainFocal
                    if (abs(factor - 1) > SAME_LENS_TOLERANCE &&
                        lenses.none { !it.front && abs(it.zoomFactor - factor) < SAME_LENS_TOLERANCE }
                    ) {
                        lenses += Lens("cam_$candId", candId, null, false, factor.toFloat(), focal.roundToInt())
                    }
                }
                // 3) Zoom-ratio-driven logical Ultra-Wide (API 30+): many OEM HALs hide physicalCameraIds
                //    from third-party apps while switching internally to the optical 0.5x/0.6x UW sensor
                //    whenever CONTROL_ZOOM_RATIO < 1.0f is requested on the primary back camera.
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && lenses.none { !it.front && it.zoomFactor < 0.90f }) {
                    val zoomRange = back.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE)
                    if (zoomRange != null && zoomRange.lower in 0.45f..0.88f) {
                        val uwFactor = snapWideFactor(zoomRange.lower)
                        val uwFocal = (mainFocal * uwFactor).roundToInt().coerceAtLeast(12)
                        lenses += Lens("back_uw_zoom", backId, null, false, uwFactor, uwFocal)
                    }
                }
                frontId?.let {
                    val focal = equivalentFocal(manager.getCameraCharacteristics(it))
                    lenses += Lens("front", it, null, true, (focal / mainFocal).toFloat(), focal.roundToInt())
                }
            } else if (frontId != null) {
                lenses += Lens("front", frontId, null, true, 1f, equivalentFocal(manager.getCameraCharacteristics(frontId)).roundToInt())
            }
            return lenses.sortedWith(compareBy<Lens> { it.front }.thenBy { it.zoomFactor })
        }

        private fun snapWideFactor(raw: Float): Float = when {
            abs(raw - 0.5f) < 0.045f -> 0.5f
            abs(raw - 0.6f) < 0.045f -> 0.6f
            abs(raw - 0.7f) < 0.045f -> 0.7f
            else -> (raw * 10f).roundToInt() / 10f
        }

        private fun facing(manager: CameraManager, id: String) =
            runCatching { manager.getCameraCharacteristics(id).get(CameraCharacteristics.LENS_FACING) }.getOrNull()

        /** 35 mm-equivalent focal length: focal length scaled by the sensor's crop factor. */
        private fun equivalentFocal(chars: CameraCharacteristics): Double {
            val focal = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: return 0.0
            val sensor = chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE) ?: return 0.0
            return focal * FULL_FRAME_DIAGONAL_MM / hypot(sensor.width.toDouble(), sensor.height.toDouble())
        }
    }
}
