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

                // Streaming from a specific physical camera needs API 28.
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                    val logical = CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA in
                        (back.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: IntArray(0))
                    if (logical) {
                        back.physicalCameraIds.forEach { physicalId ->
                            val chars = manager.getCameraCharacteristics(physicalId)
                            val activeW = chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)?.width() ?: 0
                            if (profile.minAuxSensorWidth > 0 && activeW < profile.minAuxSensorWidth) return@forEach
                            val focal = equivalentFocal(chars)
                            val factor = focal / mainFocal
                            if (abs(factor - 1) > SAME_LENS_TOLERANCE) {
                                lenses += Lens("back_$physicalId", backId, physicalId, false, factor.toFloat(), focal.roundToInt())
                            }
                        }
                    }
                }
                // On phones where Ultra-Wide / Tele are separate camera IDs (not logical children),
                // probe both remaining public back IDs and profile-configured hidden IDs (e.g. UW "2").
                if (lenses.count { !it.front } == 1) {
                    val candidates = (ids.filter { it != backId && it != frontId } + profile.extraBackCameraIds).distinct()
                    for (candId in candidates) {
                        val chars = runCatching { manager.getCameraCharacteristics(candId) }.getOrNull() ?: continue
                        if (chars.get(CameraCharacteristics.LENS_FACING) != CameraMetadata.LENS_FACING_BACK) continue
                        val activeW = chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)?.width() ?: 0
                        if (profile.minAuxSensorWidth > 0 && activeW < profile.minAuxSensorWidth) continue
                        val focal = equivalentFocal(chars)
                        if (focal <= 0.0 || mainFocal <= 0.0) continue
                        val factor = focal / mainFocal
                        if (abs(factor - 1) > SAME_LENS_TOLERANCE &&
                            lenses.none { !it.front && abs(it.zoomFactor - factor) < SAME_LENS_TOLERANCE }
                        ) {
                            lenses += Lens("cam_$candId", candId, null, false, factor.toFloat(), focal.roundToInt())
                        }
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

        private fun facing(manager: CameraManager, id: String) =
            manager.getCameraCharacteristics(id).get(CameraCharacteristics.LENS_FACING)

        /** 35 mm-equivalent focal length: focal length scaled by the sensor's crop factor. */
        private fun equivalentFocal(chars: CameraCharacteristics): Double {
            val focal = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: return 0.0
            val sensor = chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE) ?: return 0.0
            return focal * FULL_FRAME_DIAGONAL_MM / hypot(sensor.width.toDouble(), sensor.height.toDouble())
        }
    }
}
