package com.zeez.zecam.camera

import android.os.Build

/**
 * Hardware-tuned runtime profile so one zeMaster APK runs smoothly across devices:
 *  - [Id.XIAOMI_15T_PRO]: Dimensity 9400+ / Immortalis-G925 MC12 — full dual-lens GPU video,
 *    1080p60 HDR, 360-degree Horizon Lock, and GPU Smart HDR + TNR.
 *  - [Id.REDMI_NOTE_14_PRO_5G]: Dimensity 7300-Ultra / Mali-G615 MC2 — lightweight direct
 *    Camera2 + Hardware OIS/EIS video (zero heavy GPU video passes, instant launch, cool thermals),
 *    direct Ultra-Wide (ID 2) support, and full-sensor 12.5MP Photo + RAW + HDR/MFNR.
 *  - [Id.UNIVERSAL]: Safe lightweight default for any other Android phone.
 */
data class DeviceProfile(
    val id: Id,
    val displayName: String,
    /** Allow dual-physical-camera GPU video (0.6-1x / 1-5x). */
    val dualZoomVideo: Boolean,
    /** Allow single-lens 1080p60 GPU HDR video mode. */
    val video60HdrMode: Boolean,
    /** Route back video through the OpenGL GPU pipeline (Smart HDR, TNR, Horizon Lock). */
    val gpuVideoPipeline: Boolean,
    /** Allow 360-degree Horizon Lock toggle in video mode. */
    val horizonLockSupported: Boolean,
    /** Extra back camera IDs to probe directly if hidden from getCameraIdList (e.g. UW ID "2"). */
    val extraBackCameraIds: List<String>,
    /** Minimum active-array width for auxiliary back lenses (filters out low-res 2MP macro). */
    val minAuxSensorWidth: Int,
    /** Default RAW toggle state on first launch. */
    val defaultRawEnabled: Boolean,
) {
    enum class Id {
        XIAOMI_15T_PRO,
        REDMI_NOTE_14_PRO_5G,
        UNIVERSAL,
    }

    companion object {
        val current: DeviceProfile by lazy { detect() }

        private fun detect(): DeviceProfile {
            val device = Build.DEVICE.lowercase()
            val model = Build.MODEL.uppercase()
            val hardware = Build.HARDWARE.lowercase()
            return when {
                device.startsWith("klimt") || model == "2506BPN68G" -> DeviceProfile(
                    id = Id.XIAOMI_15T_PRO,
                    displayName = "Xiaomi 15T Pro",
                    dualZoomVideo = true,
                    video60HdrMode = true,
                    gpuVideoPipeline = true,
                    horizonLockSupported = true,
                    extraBackCameraIds = emptyList(),
                    minAuxSensorWidth = 0,
                    defaultRawEnabled = true,
                )
                device.startsWith("malachite") || model == "24090RA29G" || hardware.contains("mt6878") -> DeviceProfile(
                    id = Id.REDMI_NOTE_14_PRO_5G,
                    displayName = "Redmi Note 14 Pro 5G",
                    dualZoomVideo = false,
                    video60HdrMode = false,
                    gpuVideoPipeline = false,
                    horizonLockSupported = false,
                    extraBackCameraIds = listOf("2"),
                    minAuxSensorWidth = 2400,
                    defaultRawEnabled = false,
                )
                else -> DeviceProfile(
                    id = Id.UNIVERSAL,
                    displayName = "${Build.MANUFACTURER} ${Build.MODEL}",
                    dualZoomVideo = false,
                    video60HdrMode = false,
                    gpuVideoPipeline = false,
                    horizonLockSupported = false,
                    extraBackCameraIds = emptyList(),
                    minAuxSensorWidth = 2000,
                    defaultRawEnabled = false,
                )
            }
        }
    }
}
