package com.zeez.zecam.camera

import android.os.Build

/**
 * Hardware-tuned runtime profile so one zeMaster APK runs smoothly across devices:
 *  - [Id.XIAOMI_15T_PRO]: Dimensity 9400+ / Immortalis-G925 MC12 — full dual-lens GPU video,
 *    1080p60 HDR, 360-degree Horizon Lock, and GPU Smart HDR + TNR.
 *  - [Id.REDMI_NOTE_14_PRO_5G]: Dimensity 7300-Ultra / Mali-G615 MC2 — zero-overhead direct
 *    Camera2 + Hardware OIS/EIS in standard video, on-demand lightweight GPU Smart HDR (5-tap TNR)
 *    and 360-degree 1x Horizon Lock, plus safe 0.7x Ultra-Wide video (avoids Xiaomi HAL 0x9200
 *    crash on roleId 21 by using 200 Hz Gyro EIS instead of hardware EIS on Camera 2).
 *  - [Id.UNIVERSAL]: Safe lightweight default for any other Android phone.
 */
data class DeviceProfile(
    val id: Id,
    val displayName: String,
    /** Allow dual-physical-camera GPU video (0.6-1x / 1-5x). */
    val dualZoomVideo: Boolean,
    /** Allow single-lens 1080p60 GPU HDR video mode toggle (flagship 3-way selector). */
    val video60HdrMode: Boolean,
    /** Default target FPS for main 1x back video (e.g. 60fps via MediaTek HFPS on Redmi Note 14 Pro 5G). */
    val mainVideoTargetFps: Int,
    /** Max video width when running at 60fps (1920 on flagship, 1280/720p60 on mid-range ISP+GPU). */
    val highFpsVideoMaxWidth: Int,
    /** Allow GPU video features (Smart HDR, Horizon Lock, or Gyro EIS fallback). */
    val gpuVideoPipeline: Boolean,
    /**
     * When true (mid-range GPUs like Mali-G615 MC2), standard SDR video runs directly via
     * Camera2 -> MediaRecorder (zero GPU cost), spinning up the lightweight 5-tap GPU pipeline
     * only when Video HDR, Horizon Lock, or software Gyro EIS is active.
     */
    val lightweightGpuOnly: Boolean,
    /** Allow 360-degree Horizon Lock toggle in video mode (1x lens). */
    val horizonLockSupported: Boolean,
    /** Extra back camera IDs to probe directly if hidden from getCameraIdList (e.g. UW ID "2"). */
    val extraBackCameraIds: List<String>,
    /** Camera IDs where CONTROL_VIDEO_STABILIZATION_MODE_ON aborts Xiaomi HAL (fwkOpMode 0x9200). */
    val noHwEisCameraIds: Set<String>,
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
                    // Flexible dual physical streams (0.6x+1x <-> 1x+5x) across full 0.6x-10x at 30fps
                    // with 200 Hz zero-lag Gyro EIS, plus single-stream 1x HDR 60p with HW EIS.
                    dualZoomVideo = true,
                    video60HdrMode = true,
                    mainVideoTargetFps = 30,
                    // True 2K QHD (2560x1440) @ 60fps HDR with Hardware PREVIEW_STABILIZATION EIS
                    // (advertised up to 3840x2160@60fps in MediaTek availableHfpsEISMaxResolutions).
                    highFpsVideoMaxWidth = 2560,
                    gpuVideoPipeline = true,
                    lightweightGpuOnly = false,
                    horizonLockSupported = true,
                    extraBackCameraIds = emptyList(),
                    noHwEisCameraIds = emptySet(),
                    minAuxSensorWidth = 0,
                    defaultRawEnabled = true,
                )
                device.startsWith("malachite") || model == "24090RA29G" || hardware.contains("mt6878") -> DeviceProfile(
                    id = Id.REDMI_NOTE_14_PRO_5G,
                    displayName = "Redmi Note 14 Pro 5G",
                    dualZoomVideo = false,
                    video60HdrMode = false,
                    mainVideoTargetFps = 60,
                    highFpsVideoMaxWidth = 1280,
                    gpuVideoPipeline = true,
                    lightweightGpuOnly = true,
                    horizonLockSupported = true,
                    extraBackCameraIds = listOf("2"),
                    // Camera 2 (UW, roleId 21) aborts Xiaomi HAL with fwkOpMode 0x9200 if HW EIS is requested.
                    noHwEisCameraIds = setOf("2"),
                    minAuxSensorWidth = 2400,
                    defaultRawEnabled = false,
                )
                else -> DeviceProfile(
                    id = Id.UNIVERSAL,
                    displayName = "${Build.MANUFACTURER} ${Build.MODEL}",
                    dualZoomVideo = false,
                    video60HdrMode = false,
                    mainVideoTargetFps = 30,
                    highFpsVideoMaxWidth = 1280,
                    gpuVideoPipeline = true,
                    lightweightGpuOnly = true,
                    horizonLockSupported = true,
                    extraBackCameraIds = emptyList(),
                    noHwEisCameraIds = emptySet(),
                    minAuxSensorWidth = 2000,
                    defaultRawEnabled = false,
                )
            }
        }
    }
}
