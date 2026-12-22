package com.zeez.zecam.camera

import android.app.ActivityManager
import android.content.Context
import android.graphics.ImageFormat
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.params.DynamicRangeProfiles
import android.media.CamcorderProfile
import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.media.MediaFormat
import android.media.MediaRecorder
import android.os.Build
import android.util.Log

/**
 * Dynamic runtime hardware capability detector for SoC, memory, HEVC Main10 10-bit encoder,
 * and per-camera Camera2 sensor features (10-bit HLG10, 60fps HFPS+EIS max resolution, OIS, RAW).
 *
 * Replaces static guesswork so Xiaomi 15T Pro, Redmi Note 14 Pro 5G, and any other Android phone
 * automatically adapt to their real silicon & sensor capabilities.
 */
object HardwareCapabilities {

    enum class SocTier { FLAGSHIP, MIDRANGE, ENTRY }

    data class SystemInfo(
        val socModel: String,
        val hardware: String,
        val cpuCores: Int,
        val totalRamGb: Float,
        val tier: SocTier,
        val hevcMain10Supported: Boolean,
    )

    data class CameraSensorCaps(
        val cameraId: String,
        val supportsTenBitHlg: Boolean,
        val supportsTenBitHdr10: Boolean,
        val supportsRaw: Boolean,
        val supportsPreviewStab: Boolean,
        val supportsOis: Boolean,
        val max60FpsWidth: Int,
        val max60FpsEisWidth: Int,
    )

    private const val TAG = "zeMaster"
    private const val VENDOR_AVAILABLE_HFPS_MAX_RES = "com.mediatek.streamingfeature.availableHfpsMaxResolutions"
    private const val VENDOR_AVAILABLE_HFPS_EIS_MAX_RES = "com.mediatek.streamingfeature.availableHfpsEISMaxResolutions"

    @Volatile
    private var cachedSystem: SystemInfo? = null

    fun system(context: Context): SystemInfo {
        cachedSystem?.let { return it }
        val soc = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            Build.SOC_MODEL.orEmpty().trim()
        } else {
            ""
        }
        val hw = Build.HARDWARE.orEmpty().trim()
        val cores = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)
        val ramGb = runCatching {
            val am = context.getSystemService(ActivityManager::class.java)
            val mi = ActivityManager.MemoryInfo()
            am.getMemoryInfo(mi)
            mi.totalMem / (1024f * 1024f * 1024f)
        }.getOrDefault(6f)

        val tier = classifySoc(soc, hw, ramGb, cores)
        val main10 = probeHevcMain10Encoder()

        val info = SystemInfo(
            socModel = soc.ifBlank { hw },
            hardware = hw,
            cpuCores = cores,
            totalRamGb = ramGb,
            tier = tier,
            hevcMain10Supported = main10,
        )
        cachedSystem = info
        Log.i(
            TAG,
            "HardwareCapabilities: SoC=${info.socModel} (hw=${info.hardware}), " +
                "cores=${info.cpuCores}, RAM=${"%.1f".format(info.totalRamGb)}GB, " +
                "tier=${info.tier}, HEVC_Main10=${info.hevcMain10Supported}",
        )
        return info
    }

    /** Probes real Camera2 sensor capabilities for [cameraId] from its [CameraCharacteristics]. */
    fun probeCamera(cameraId: String, chars: CameraCharacteristics): CameraSensorCaps {
        val caps = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: IntArray(0)
        val raw = CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_RAW in caps

        var hlg10 = false
        var hdr10 = false
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            val tenBitCap = CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_DYNAMIC_RANGE_TEN_BIT in caps
            val profiles = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_DYNAMIC_RANGE_PROFILES)
                ?.supportedProfiles.orEmpty()
            hlg10 = tenBitCap && DynamicRangeProfiles.HLG10 in profiles
            hdr10 = tenBitCap && DynamicRangeProfiles.HDR10 in profiles
        }

        val eisModes = chars.get(CameraCharacteristics.CONTROL_AVAILABLE_VIDEO_STABILIZATION_MODES) ?: IntArray(0)
        val previewStab = Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_PREVIEW_STABILIZATION in eisModes
        val ois = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)
            ?.contains(CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON) == true

        val fpsRanges = chars.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES).orEmpty()
        val hasFixed60 = fpsRanges.any { it.upper >= 60 && it.lower >= 60 }
        val hasAny60Range = fpsRanges.any { it.upper >= 60 }
        val map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
        // Probe standard Camera2 StreamConfigurationMap minFrameDuration (<= 17.8ms) across
        // SurfaceTexture, MediaRecorder, and YUV_420_888 so Snapdragon, Exynos, Tensor, and
        // MediaTek devices advertise their true 720p/1080p/2K/4K 60fps width universally.
        val stdMapMax60W = if (hasAny60Range && map != null) {
            runCatching {
                val texSizes = map.getOutputSizes(SurfaceTexture::class.java).orEmpty()
                val recSizes = map.getOutputSizes(MediaRecorder::class.java).orEmpty()
                val yuvSizes = map.getOutputSizes(ImageFormat.YUV_420_888).orEmpty()
                val texMax = texSizes.filter { sz ->
                    sz.width >= 1280 && sz.height >= 720 &&
                        map.getOutputMinFrameDuration(SurfaceTexture::class.java, sz) in 1L..17_800_000L
                }.maxOfOrNull { it.width } ?: 0
                val recMax = recSizes.filter { sz ->
                    sz.width >= 1280 && sz.height >= 720 &&
                        map.getOutputMinFrameDuration(MediaRecorder::class.java, sz) in 1L..17_800_000L
                }.maxOfOrNull { it.width } ?: 0
                val yuvMax = yuvSizes.filter { sz ->
                    sz.width >= 1280 && sz.height >= 720 &&
                        map.getOutputMinFrameDuration(ImageFormat.YUV_420_888, sz) in 1L..17_800_000L
                }.maxOfOrNull { it.width } ?: 0
                maxOf(texMax, recMax, yuvMax)
            }.getOrDefault(0)
        } else {
            0
        }
        val highSpeedMax60W = if (map != null) {
            runCatching {
                map.highSpeedVideoSizes.orEmpty().filter { sz ->
                    sz.width >= 1280 && sz.height >= 720 &&
                        map.getHighSpeedVideoFpsRangesFor(sz).any { it.upper >= 60 }
                }.maxOfOrNull { it.width } ?: 0
            }.getOrDefault(0)
        } else {
            0
        }
        val camcorderMax60W = if (hasAny60Range) {
            probeCamcorder60Width(cameraId)
        } else {
            0
        }
        val hfpsMaxW = parseMax60Width(chars, VENDOR_AVAILABLE_HFPS_MAX_RES)
        val hfpsEisMaxW = parseMax60Width(chars, VENDOR_AVAILABLE_HFPS_EIS_MAX_RES)
        val max60W = maxOf(
            hfpsMaxW,
            stdMapMax60W,
            highSpeedMax60W,
            camcorderMax60W,
            if (hasFixed60) 1920 else 0,
        )
        val max60EisW = when {
            hfpsEisMaxW > 0 -> hfpsEisMaxW
            max60W > 0 && (previewStab || eisModes.contains(CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_ON)) ->
                maxOf(stdMapMax60W, minOf(max60W, 1920))
            else -> 0
        }

        return CameraSensorCaps(
            cameraId = cameraId,
            supportsTenBitHlg = hlg10,
            supportsTenBitHdr10 = hdr10,
            supportsRaw = raw,
            supportsPreviewStab = previewStab,
            supportsOis = ois,
            max60FpsWidth = max60W,
            max60FpsEisWidth = max60EisW,
        )
    }

    private fun classifySoc(soc: String, hw: String, ramGb: Float, cores: Int): SocTier {
        val id = "$soc $hw".uppercase()
        val flagshipHints = listOf(
            "MT6993", "MT6991", "MT6989", "MT6985", "MT6983", // Dimensity 9500, 9400+, 9400, 9300, 9200, 9000
            "SM8850", "SM8750", "SM8650", "SM8550", "SM8475", // Snapdragon 8 Elite 2, 8 Elite, 8 Gen 3, 8 Gen 2, 8+ Gen 1
            "TENSOR G5", "TENSOR G4", "TENSOR G3",
            "S5E9955", "EXYNOS 2500", "S5E9945", "EXYNOS 2400",
        )
        if (flagshipHints.any { it in id }) return SocTier.FLAGSHIP

        val midrangeHints = listOf(
            "MT6899", "MT6897", "MT6895", "MT6886", "MT6878", "MT6877", // Dimensity 8400, 8300, 8100, 7300, 7200, 7050
            "SM7750", "SM7675", "SM7550", "SM7475", "SM7450", // Snapdragon 7 Gen 4, 7+ Gen 3, 7 Gen 3, 7s Gen 2
            "S5E8845", "EXYNOS 1480", "EXYNOS 1580",
        )
        if (midrangeHints.any { it in id }) return SocTier.MIDRANGE

        return when {
            ramGb >= 10.5f && cores >= 8 -> SocTier.FLAGSHIP
            ramGb >= 5.5f && cores >= 8 -> SocTier.MIDRANGE
            else -> SocTier.ENTRY
        }
    }

    private fun probeHevcMain10Encoder(): Boolean = runCatching {
        val list = MediaCodecList(MediaCodecList.REGULAR_CODECS)
        list.codecInfos.any { info ->
            if (!info.isEncoder) return@any false
            val isHw = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                info.isHardwareAccelerated
            } else {
                !info.name.startsWith("OMX.google.") && !info.name.startsWith("c2.android.")
            }
            if (!isHw) return@any false
            if (MediaFormat.MIMETYPE_VIDEO_HEVC !in info.supportedTypes) return@any false
            val caps = info.getCapabilitiesForType(MediaFormat.MIMETYPE_VIDEO_HEVC)
            caps.profileLevels.any {
                it.profile == MediaCodecInfo.CodecProfileLevel.HEVCProfileMain10 ||
                    it.profile == MediaCodecInfo.CodecProfileLevel.HEVCProfileMain10HDR10 ||
                    (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q &&
                        it.profile == MediaCodecInfo.CodecProfileLevel.HEVCProfileMain10HDR10Plus)
            }
        }
    }.getOrDefault(false)

    @Suppress("DEPRECATION")
    private fun probeCamcorder60Width(cameraId: String): Int {
        val idInt = cameraId.toIntOrNull() ?: return 0
        val candidates = listOf(
            CamcorderProfile.QUALITY_2160P,
            CamcorderProfile.QUALITY_QHD,
            CamcorderProfile.QUALITY_1080P,
            CamcorderProfile.QUALITY_720P,
        )
        var bestW = 0
        for (q in candidates) {
            val w = runCatching {
                if (CamcorderProfile.hasProfile(idInt, q)) {
                    val p = CamcorderProfile.get(idInt, q)
                    if (p != null && p.videoFrameRate >= 58) maxOf(p.videoFrameWidth, p.videoFrameHeight) else 0
                } else {
                    0
                }
            }.getOrDefault(0)
            if (w > bestW) bestW = w
        }
        return bestW
    }

    @Suppress("UNCHECKED_CAST")
    private fun parseMax60Width(chars: CameraCharacteristics, keyName: String): Int {
        val key = chars.keys.firstOrNull { it.name == keyName } as? CameraCharacteristics.Key<IntArray>
            ?: return 0
        val table = runCatching { chars.get(key) }.getOrNull() ?: return 0
        var bestW = 0
        var i = 0
        while (i + 2 < table.size) {
            val w = table[i]
            val fps = table[i + 2]
            if (fps >= 60 && w > bestW) bestW = w
            i += 3
        }
        return bestW
    }
}
