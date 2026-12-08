package com.zeez.zecam.filter

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.ConcurrentHashMap
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

/**
 * Generates and caches 33x33x33 3D RGB lookup tables for each [PhotoFilter].
 *
 * Both the live GLES 3.0 preview (`GL_TEXTURE_3D`, RGBA8) and full-resolution CPU JPEG
 * processing (packed RGB IntArray) read from the exact same table, ensuring 100% WYSIWYG parity
 * between viewfinder and saved photo.
 */
object PhotoFilterLut {

    /** Cube dimension per RGB axis (standard cinema/photo 33^3 LUT). */
    const val SIZE = 33
    private const val MAX_IDX = SIZE - 1

    class LutData(
        /** Packed RGBA8 bytes ordered R-fastest, G-middle, B-slowest for GL_TEXTURE_3D upload. */
        val rgbaBytes: ByteArray,
        /** Packed RGB 0..255 ints ordered R-fastest, G-middle, B-slowest for fast CPU trilinear lookup. */
        val rgbTable: IntArray,
    ) {
        fun asDirectByteBuffer(): ByteBuffer =
            ByteBuffer.allocateDirect(rgbaBytes.size)
                .order(ByteOrder.nativeOrder())
                .put(rgbaBytes)
                .apply { position(0) }
    }

    private val cache = ConcurrentHashMap<PhotoFilter, LutData>()

    fun get(filter: PhotoFilter): LutData = cache.getOrPut(filter) { build(filter) }

    /** Pre-warms a single pack off the main thread so switching presets inside it has zero latency. */
    fun warmPack(pack: PhotoFilter.Pack) {
        pack.filters().forEach { get(it) }
    }

    private data class HueBand(
        val centerDeg: Double,
        val widthDeg: Double,
        val hueShiftDeg: Double = 0.0,
        val satMul: Double = 1.0,
        val lumaShift: Double = 0.0,
    )

    private data class GradeSpec(
        // Optional monochrome channel mix (rW, gW, bW) applied before tone curve for true B&W film stocks
        val monoR: Double = 0.0,
        val monoG: Double = 0.0,
        val monoB: Double = 0.0,
        val isMonochrome: Boolean = false,
        // Exposure / tone curve
        val exposureMul: Double = 1.0,
        val contrast: Double = 1.0,          // S-curve steepness (>1 punchier, <1 softer)
        val midGamma: Double = 1.0,          // >1 darker mids, <1 brighter mids
        // Per-channel black lift (toe) & highlight rolloff (ceiling)
        val toeR: Double = 0.0,
        val toeG: Double = 0.0,
        val toeB: Double = 0.0,
        val ceilR: Double = 1.0,
        val ceilG: Double = 1.0,
        val ceilB: Double = 1.0,
        val shoulderSoftness: Double = 0.0,  // 0..0.35 smooth highlight compression
        // 3-way split-toning RGB casts
        val shadowTintR: Double = 0.0,
        val shadowTintG: Double = 0.0,
        val shadowTintB: Double = 0.0,
        val midTintR: Double = 0.0,
        val midTintG: Double = 0.0,
        val midTintB: Double = 0.0,
        val highTintR: Double = 0.0,
        val highTintG: Double = 0.0,
        val highTintB: Double = 0.0,
        // Global color balance
        val saturation: Double = 1.0,
        val vibrance: Double = 0.0,          // boosts muted colors, protects skin
        // Selective 7-band HSL tweaks
        val bands: List<HueBand> = emptyList(),
    )

    private fun specFor(filter: PhotoFilter): GradeSpec = when (filter) {
        PhotoFilter.NONE -> GradeSpec()

        // ═══════════════════════════════════════════════════════════════════════════════════════════
        // PACK: CUSTOM (4 tones extracted from reference photos)
        // ═══════════════════════════════════════════════════════════════════════════════════════════

        // Reference 1: Urban Editorial / Liberty
        PhotoFilter.AMBER -> GradeSpec(
            exposureMul = 0.98,
            contrast = 1.07,
            midGamma = 1.04,
            toeR = 0.088, toeG = 0.065, toeB = 0.036,
            ceilR = 0.955, ceilG = 0.920, ceilB = 0.900,
            shoulderSoftness = 0.14,
            shadowTintR = 0.022, shadowTintG = 0.005, shadowTintB = -0.024,
            midTintR = 0.006, midTintG = 0.000, midTintB = -0.006,
            highTintR = 0.016, highTintG = 0.004, highTintB = -0.012,
            saturation = 0.86,
            vibrance = -0.04,
            bands = listOf(
                HueBand(0.0, 26.0, hueShiftDeg = 4.0, satMul = 0.92, lumaShift = -0.01),
                HueBand(28.0, 22.0, hueShiftDeg = 2.0, satMul = 0.95, lumaShift = 0.015),
                HueBand(56.0, 24.0, hueShiftDeg = -8.0, satMul = 0.88, lumaShift = -0.02),
                HueBand(118.0, 38.0, hueShiftDeg = -18.0, satMul = 0.70, lumaShift = -0.04),
                HueBand(188.0, 26.0, hueShiftDeg = 8.0, satMul = 0.62, lumaShift = 0.01),
                HueBand(222.0, 30.0, hueShiftDeg = -10.0, satMul = 0.58, lumaShift = 0.02),
                HueBand(295.0, 35.0, hueShiftDeg = 8.0, satMul = 0.72, lumaShift = -0.02),
            ),
        )

        // Reference 2: Record Shop / Street Cinema
        PhotoFilter.VINYL -> GradeSpec(
            exposureMul = 0.96,
            contrast = 1.12,
            midGamma = 1.07,
            toeR = 0.078, toeG = 0.075, toeB = 0.064,
            ceilR = 0.925, ceilG = 0.885, ceilB = 0.830,
            shoulderSoftness = 0.18,
            shadowTintR = -0.008, shadowTintG = 0.006, shadowTintB = 0.004,
            midTintR = -0.009, midTintG = 0.014, midTintB = -0.007,
            highTintR = 0.032, highTintG = 0.014, highTintB = -0.042,
            saturation = 0.84,
            vibrance = 0.05,
            bands = listOf(
                HueBand(0.0, 26.0, hueShiftDeg = -2.0, satMul = 1.12, lumaShift = -0.055),
                HueBand(28.0, 22.0, hueShiftDeg = 2.0, satMul = 0.92, lumaShift = 0.01),
                HueBand(56.0, 24.0, hueShiftDeg = -6.0, satMul = 0.88, lumaShift = -0.02),
                HueBand(118.0, 36.0, hueShiftDeg = 10.0, satMul = 0.74, lumaShift = -0.05),
                HueBand(188.0, 26.0, hueShiftDeg = 2.0, satMul = 1.14, lumaShift = -0.045),
                HueBand(222.0, 30.0, hueShiftDeg = -14.0, satMul = 0.78, lumaShift = -0.07),
                HueBand(295.0, 35.0, hueShiftDeg = 6.0, satMul = 0.72, lumaShift = -0.04),
            ),
        )

        // Reference 3: Sunlit Petals & Sky
        PhotoFilter.IVORY -> GradeSpec(
            exposureMul = 1.03,
            contrast = 1.08,
            midGamma = 0.98,
            toeR = 0.046, toeG = 0.043, toeB = 0.018,
            ceilR = 0.995, ceilG = 0.972, ceilB = 0.955,
            shoulderSoftness = 0.07,
            shadowTintR = 0.012, shadowTintG = 0.010, shadowTintB = -0.020,
            midTintR = -0.004, midTintG = -0.001, midTintB = 0.008,
            highTintR = 0.026, highTintG = 0.002, highTintB = -0.024,
            saturation = 0.98,
            vibrance = 0.06,
            bands = listOf(
                HueBand(0.0, 26.0, hueShiftDeg = 4.0, satMul = 0.94, lumaShift = 0.01),
                HueBand(28.0, 22.0, hueShiftDeg = 1.0, satMul = 0.94, lumaShift = 0.025),
                HueBand(56.0, 24.0, hueShiftDeg = -6.0, satMul = 0.94, lumaShift = -0.01),
                HueBand(118.0, 38.0, hueShiftDeg = -18.0, satMul = 0.84, lumaShift = -0.05),
                HueBand(188.0, 26.0, hueShiftDeg = 12.0, satMul = 0.96, lumaShift = -0.04),
                HueBand(220.0, 32.0, hueShiftDeg = -2.0, satMul = 1.12, lumaShift = -0.075),
                HueBand(295.0, 35.0, hueShiftDeg = -6.0, satMul = 0.86, lumaShift = -0.02),
            ),
        )

        // Reference 4: Wind Turbines & Golden Meadow
        PhotoFilter.MEADOW -> GradeSpec(
            exposureMul = 1.02,
            contrast = 1.16,
            midGamma = 0.99,
            toeR = 0.026, toeG = 0.030, toeB = 0.002,
            ceilR = 0.975, ceilG = 0.992, ceilB = 1.000,
            shoulderSoftness = 0.06,
            shadowTintR = 0.016, shadowTintG = 0.018, shadowTintB = -0.030,
            midTintR = -0.005, midTintG = 0.007, midTintB = 0.002,
            highTintR = -0.014, highTintG = 0.007, highTintB = 0.014,
            saturation = 1.07,
            vibrance = 0.12,
            bands = listOf(
                HueBand(0.0, 25.0, hueShiftDeg = 2.0, satMul = 1.04, lumaShift = -0.01),
                HueBand(28.0, 20.0, hueShiftDeg = 1.0, satMul = 0.98, lumaShift = 0.005),
                HueBand(54.0, 24.0, hueShiftDeg = -5.0, satMul = 1.16, lumaShift = -0.025),
                HueBand(112.0, 42.0, hueShiftDeg = -26.0, satMul = 1.15, lumaShift = -0.03),
                HueBand(195.0, 28.0, hueShiftDeg = 6.0, satMul = 1.16, lumaShift = -0.02),
                HueBand(218.0, 28.0, hueShiftDeg = -8.0, satMul = 1.16, lumaShift = -0.035),
                HueBand(295.0, 35.0, hueShiftDeg = 0.0, satMul = 0.95, lumaShift = -0.01),
            ),
        )

        // ═══════════════════════════════════════════════════════════════════════════════════════════
        // PACK: FUJI (Fujifilm Film Simulations)
        // ═══════════════════════════════════════════════════════════════════════════════════════════

        // Classic Chrome: firm deep cool-cyan shadows, suppressed highlights, muted reds, cyan-shifted blues
        PhotoFilter.FUJI_CLASSIC_CHROME -> GradeSpec(
            exposureMul = 0.98,
            contrast = 1.15,
            midGamma = 1.06,
            toeR = 0.020, toeG = 0.026, toeB = 0.030,
            ceilR = 0.930, ceilG = 0.924, ceilB = 0.908,
            shoulderSoftness = 0.22,
            shadowTintR = -0.014, shadowTintG = 0.003, shadowTintB = 0.012,
            midTintR = 0.002, midTintG = 0.002, midTintB = -0.004,
            highTintR = 0.010, highTintG = 0.004, highTintB = -0.010,
            saturation = 0.82,
            vibrance = -0.03,
            bands = listOf(
                HueBand(0.0, 26.0, hueShiftDeg = 7.0, satMul = 0.76, lumaShift = -0.04),     // Reds lose heat -> brownish/terracotta
                HueBand(28.0, 22.0, hueShiftDeg = 4.0, satMul = 0.86, lumaShift = -0.005),   // Skin -> classic slightly olive/tan documentary
                HueBand(56.0, 24.0, hueShiftDeg = -5.0, satMul = 0.90, lumaShift = -0.015),  // Yellows -> subtle warm magazine print
                HueBand(118.0, 38.0, hueShiftDeg = -8.0, satMul = 0.76, lumaShift = -0.045), // Greens -> restrained olive-pine
                HueBand(188.0, 26.0, hueShiftDeg = -4.0, satMul = 0.88, lumaShift = -0.025), // Cyans -> muted teal
                HueBand(222.0, 32.0, hueShiftDeg = -18.0, satMul = 0.82, lumaShift = -0.045),// Blues -> signature cyan/teal shift
                HueBand(300.0, 36.0, hueShiftDeg = 6.0, satMul = 0.68, lumaShift = -0.03),   // Magentas -> heavily reined in
            ),
        )

        // Classic Negative: Superia punchy contrast, teal/green-blue shadows, warm amber-magenta highlights, vibrant reds
        PhotoFilter.FUJI_CLASSIC_NEG -> GradeSpec(
            exposureMul = 0.99,
            contrast = 1.24,
            midGamma = 1.05,
            toeR = 0.006, toeG = 0.022, toeB = 0.024,
            ceilR = 0.990, ceilG = 0.958, ceilB = 0.920,
            shoulderSoftness = 0.12,
            shadowTintR = -0.026, shadowTintG = 0.012, shadowTintB = 0.018,
            midTintR = 0.004, midTintG = -0.002, midTintB = -0.004,
            highTintR = 0.028, highTintG = 0.004, highTintB = -0.026,
            saturation = 0.95,
            vibrance = 0.09,
            bands = listOf(
                HueBand(0.0, 26.0, hueShiftDeg = 4.0, satMul = 1.16, lumaShift = -0.03),     // Reds -> punchy orange-red / hot crimson
                HueBand(28.0, 22.0, hueShiftDeg = -2.0, satMul = 1.02, lumaShift = 0.01),    // Skin/Orange -> warm retro pop
                HueBand(56.0, 24.0, hueShiftDeg = -8.0, satMul = 0.98, lumaShift = -0.02),   // Yellows -> rich amber
                HueBand(118.0, 38.0, hueShiftDeg = -12.0, satMul = 0.84, lumaShift = -0.05), // Greens -> vintage yellow-olive
                HueBand(188.0, 26.0, hueShiftDeg = -6.0, satMul = 1.04, lumaShift = -0.035), // Cyans -> deep teal
                HueBand(222.0, 32.0, hueShiftDeg = -16.0, satMul = 0.90, lumaShift = -0.045),// Blues -> cyan/teal Superia shift
                HueBand(300.0, 35.0, hueShiftDeg = 8.0, satMul = 0.96, lumaShift = -0.02),   // Magentas -> warm retro berry
            ),
        )

        // Reala Ace: faithful high-resolution print, crisp clean highlights, open shadows, honest royal blues & natural skin
        PhotoFilter.FUJI_REALA_ACE -> GradeSpec(
            exposureMul = 1.01,
            contrast = 1.09,
            midGamma = 0.99,
            toeR = 0.016, toeG = 0.018, toeB = 0.020,
            ceilR = 0.995, ceilG = 0.990, ceilB = 0.984,
            shoulderSoftness = 0.08,
            shadowTintR = -0.003, shadowTintG = 0.000, shadowTintB = 0.004,
            midTintR = 0.002, midTintG = 0.001, midTintB = -0.002,
            highTintR = 0.006, highTintG = 0.002, highTintB = -0.006,
            saturation = 0.93,
            vibrance = 0.06,
            bands = listOf(
                HueBand(0.0, 25.0, hueShiftDeg = 0.0, satMul = 0.96, lumaShift = -0.01),     // Honest reds
                HueBand(28.0, 22.0, hueShiftDeg = 1.0, satMul = 0.95, lumaShift = 0.012),    // Exceptional natural skin warmth
                HueBand(56.0, 24.0, hueShiftDeg = -2.0, satMul = 0.94, lumaShift = 0.0),     // Clean yellows
                HueBand(118.0, 38.0, hueShiftDeg = 2.0, satMul = 0.94, lumaShift = -0.015),  // Natural cool-separated greens
                HueBand(188.0, 26.0, hueShiftDeg = 4.0, satMul = 0.96, lumaShift = -0.01),   // Clean cyans
                HueBand(222.0, 32.0, hueShiftDeg = 2.0, satMul = 1.04, lumaShift = -0.03),   // Rich royal blues (no cyan drift)
                HueBand(300.0, 35.0, hueShiftDeg = 0.0, satMul = 0.92, lumaShift = -0.01),   // Faithful magentas
            ),
        )

        // Nostalgic Neg.: 1970s American color print, soft amber-golden highlights, rich deep reds, calm blues
        PhotoFilter.FUJI_NOSTALGIC_NEG -> GradeSpec(
            exposureMul = 1.00,
            contrast = 1.05,
            midGamma = 1.01,
            toeR = 0.036, toeG = 0.028, toeB = 0.014,
            ceilR = 0.988, ceilG = 0.946, ceilB = 0.882,
            shoulderSoftness = 0.16,
            shadowTintR = 0.010, shadowTintG = 0.002, shadowTintB = -0.014,
            midTintR = 0.018, midTintG = 0.006, midTintB = -0.022,
            highTintR = 0.034, highTintG = 0.014, highTintB = -0.040,
            saturation = 0.94,
            vibrance = 0.04,
            bands = listOf(
                HueBand(0.0, 26.0, hueShiftDeg = -2.0, satMul = 1.10, lumaShift = -0.04),    // Deep rich 70s reds
                HueBand(28.0, 22.0, hueShiftDeg = 2.0, satMul = 1.04, lumaShift = 0.01),     // Warm sunlit orange/skin
                HueBand(56.0, 24.0, hueShiftDeg = -4.0, satMul = 1.08, lumaShift = -0.01),   // Golden amber yellows
                HueBand(118.0, 38.0, hueShiftDeg = -16.0, satMul = 0.80, lumaShift = -0.035),// Warm autumn olive greens
                HueBand(188.0, 26.0, hueShiftDeg = -4.0, satMul = 0.78, lumaShift = -0.02),  // Mellowed cyans
                HueBand(222.0, 32.0, hueShiftDeg = -8.0, satMul = 0.76, lumaShift = -0.03),  // Subdued nostalgic blues
                HueBand(300.0, 35.0, hueShiftDeg = 6.0, satMul = 0.82, lumaShift = -0.02),   // Warm subdued purples
            ),
        )

        // Eterna (Cinema): flat low-contrast motion picture stock, soft highlight roll-off, lifted shadows, calm palette
        PhotoFilter.FUJI_ETERNA -> GradeSpec(
            exposureMul = 0.99,
            contrast = 0.88,
            midGamma = 0.98,
            toeR = 0.062, toeG = 0.066, toeB = 0.068,
            ceilR = 0.916, ceilG = 0.914, ceilB = 0.904,
            shoulderSoftness = 0.24,
            shadowTintR = -0.005, shadowTintG = 0.002, shadowTintB = 0.006,
            midTintR = 0.000, midTintG = 0.002, midTintB = -0.002,
            highTintR = 0.008, highTintG = 0.004, highTintB = -0.008,
            saturation = 0.74,
            vibrance = -0.04,
            bands = listOf(
                HueBand(0.0, 26.0, hueShiftDeg = 2.0, satMul = 0.88, lumaShift = -0.01),
                HueBand(28.0, 22.0, hueShiftDeg = 1.0, satMul = 0.90, lumaShift = 0.01),
                HueBand(56.0, 24.0, hueShiftDeg = -3.0, satMul = 0.86, lumaShift = -0.01),
                HueBand(118.0, 38.0, hueShiftDeg = 4.0, satMul = 0.84, lumaShift = -0.02),
                HueBand(188.0, 26.0, hueShiftDeg = 0.0, satMul = 0.88, lumaShift = -0.01),
                HueBand(222.0, 32.0, hueShiftDeg = -6.0, satMul = 0.84, lumaShift = -0.015),
                HueBand(300.0, 35.0, hueShiftDeg = 0.0, satMul = 0.80, lumaShift = -0.01),
            ),
        )

        // Acros (B&W): fine-art Neopan Acros monochrome with subtle Ye-G optical response & rich inked blacks
        PhotoFilter.FUJI_ACROS -> GradeSpec(
            isMonochrome = true,
            monoR = 0.34, monoG = 0.56, monoB = 0.10,
            exposureMul = 1.01,
            contrast = 1.18,
            midGamma = 1.02,
            toeR = 0.014, toeG = 0.014, toeB = 0.016,
            ceilR = 0.988, ceilG = 0.990, ceilB = 0.994,
            shoulderSoftness = 0.08,
            shadowTintR = -0.002, shadowTintG = 0.000, shadowTintB = 0.003,
            highTintR = 0.002, highTintG = 0.002, highTintB = 0.000,
        )

        // ═══════════════════════════════════════════════════════════════════════════════════════════
        // PACK: LEICA (Leica Looks color & monochrome science)
        // ═══════════════════════════════════════════════════════════════════════════════════════════

        // Leica Authentic: understated optical documentary rendering, rich shadow depth, organic highlight roll-off
        PhotoFilter.LEICA_AUTHENTIC -> GradeSpec(
            exposureMul = 0.98,
            contrast = 1.14,
            midGamma = 1.06,
            toeR = 0.010, toeG = 0.010, toeB = 0.009,
            ceilR = 0.972, ceilG = 0.966, ceilB = 0.954,
            shoulderSoftness = 0.14,
            shadowTintR = 0.002, shadowTintG = 0.001, shadowTintB = -0.003,
            midTintR = 0.003, midTintG = 0.001, midTintB = -0.004,
            highTintR = 0.008, highTintG = 0.003, highTintB = -0.008,
            saturation = 0.89,
            vibrance = 0.02,
            bands = listOf(
                HueBand(0.0, 26.0, hueShiftDeg = -1.0, satMul = 0.94, lumaShift = -0.03),    // Deep refined Leica reds
                HueBand(28.0, 22.0, hueShiftDeg = 1.0, satMul = 0.94, lumaShift = 0.005),    // Natural organic skin tones
                HueBand(56.0, 24.0, hueShiftDeg = -4.0, satMul = 0.90, lumaShift = -0.015),  // Restrained warm yellows
                HueBand(118.0, 38.0, hueShiftDeg = -6.0, satMul = 0.86, lumaShift = -0.035), // Deep organic foliage greens
                HueBand(188.0, 26.0, hueShiftDeg = 2.0, satMul = 0.90, lumaShift = -0.02),   // Understated cyans
                HueBand(222.0, 32.0, hueShiftDeg = 0.0, satMul = 0.92, lumaShift = -0.04),   // Deep authentic blues
                HueBand(300.0, 35.0, hueShiftDeg = 0.0, satMul = 0.88, lumaShift = -0.02),   // Controlled magentas
            ),
        )

        // Leica Vibrant: bright open modern contrast, rich clean primary colors without neon harshness
        PhotoFilter.LEICA_VIBRANT -> GradeSpec(
            exposureMul = 1.03,
            contrast = 1.13,
            midGamma = 0.96,
            toeR = 0.014, toeG = 0.016, toeB = 0.019,
            ceilR = 0.996, ceilG = 0.996, ceilB = 0.996,
            shoulderSoftness = 0.07,
            shadowTintR = -0.002, shadowTintG = 0.001, shadowTintB = 0.004,
            midTintR = 0.002, midTintG = 0.002, midTintB = 0.000,
            highTintR = 0.003, highTintG = 0.002, highTintB = -0.002,
            saturation = 1.10,
            vibrance = 0.12,
            bands = listOf(
                HueBand(0.0, 25.0, hueShiftDeg = 0.0, satMul = 1.08, lumaShift = -0.01),     // Crisp lively reds
                HueBand(28.0, 20.0, hueShiftDeg = 1.0, satMul = 0.97, lumaShift = 0.012),    // Clean protected skin
                HueBand(56.0, 24.0, hueShiftDeg = -2.0, satMul = 1.06, lumaShift = 0.0),     // Bright clean yellows
                HueBand(118.0, 38.0, hueShiftDeg = -2.0, satMul = 1.05, lumaShift = -0.01),  // Fresh lively greens
                HueBand(188.0, 26.0, hueShiftDeg = 2.0, satMul = 1.08, lumaShift = -0.01),   // Crisp cyans
                HueBand(222.0, 32.0, hueShiftDeg = -2.0, satMul = 1.12, lumaShift = -0.025), // Vibrant sky blues
                HueBand(300.0, 35.0, hueShiftDeg = 0.0, satMul = 1.02, lumaShift = -0.01),   // Balanced magentas
            ),
        )

        // Leica Classic: analog cinema look, matte lifted shadows, softened highlights, warm earthy patina
        PhotoFilter.LEICA_CLASSIC -> GradeSpec(
            exposureMul = 0.98,
            contrast = 1.04,
            midGamma = 1.03,
            toeR = 0.056, toeG = 0.050, toeB = 0.042,
            ceilR = 0.938, ceilG = 0.922, ceilB = 0.896,
            shoulderSoftness = 0.18,
            shadowTintR = 0.008, shadowTintG = 0.002, shadowTintB = -0.008,
            midTintR = 0.008, midTintG = 0.003, midTintB = -0.010,
            highTintR = 0.016, highTintG = 0.006, highTintB = -0.018,
            saturation = 0.83,
            vibrance = -0.02,
            bands = listOf(
                HueBand(0.0, 26.0, hueShiftDeg = 3.0, satMul = 0.90, lumaShift = -0.02),
                HueBand(28.0, 22.0, hueShiftDeg = 2.0, satMul = 0.92, lumaShift = 0.01),
                HueBand(56.0, 24.0, hueShiftDeg = -6.0, satMul = 0.88, lumaShift = -0.015),
                HueBand(118.0, 38.0, hueShiftDeg = -14.0, satMul = 0.78, lumaShift = -0.03),
                HueBand(188.0, 26.0, hueShiftDeg = 2.0, satMul = 0.78, lumaShift = -0.01),
                HueBand(222.0, 32.0, hueShiftDeg = -8.0, satMul = 0.78, lumaShift = -0.02),
                HueBand(300.0, 35.0, hueShiftDeg = 6.0, satMul = 0.76, lumaShift = -0.02),
            ),
        )

        // Leica Brass: golden-hour metallic amber patina, warm midtone emphasis, deep bronze shadows
        PhotoFilter.LEICA_BRASS -> GradeSpec(
            exposureMul = 1.01,
            contrast = 1.11,
            midGamma = 1.02,
            toeR = 0.034, toeG = 0.024, toeB = 0.008,
            ceilR = 0.990, ceilG = 0.948, ceilB = 0.858,
            shoulderSoftness = 0.12,
            shadowTintR = 0.016, shadowTintG = 0.006, shadowTintB = -0.022,
            midTintR = 0.026, midTintG = 0.012, midTintB = -0.034,
            highTintR = 0.032, highTintG = 0.014, highTintB = -0.044,
            saturation = 0.94,
            vibrance = 0.05,
            bands = listOf(
                HueBand(0.0, 26.0, hueShiftDeg = 5.0, satMul = 0.98, lumaShift = -0.02),     // Warm burnished copper-red
                HueBand(28.0, 22.0, hueShiftDeg = 3.0, satMul = 1.04, lumaShift = 0.012),    // Golden-hour skin glow
                HueBand(54.0, 26.0, hueShiftDeg = -5.0, satMul = 1.14, lumaShift = -0.01),   // Brushed brass gold
                HueBand(116.0, 40.0, hueShiftDeg = -22.0, satMul = 0.76, lumaShift = -0.03), // Warm bronze-olive foliage
                HueBand(188.0, 26.0, hueShiftDeg = -4.0, satMul = 0.68, lumaShift = -0.01),  // Softened warm teal
                HueBand(222.0, 32.0, hueShiftDeg = -10.0, satMul = 0.66, lumaShift = -0.02), // Muted twilight slate blue
                HueBand(300.0, 35.0, hueShiftDeg = 10.0, satMul = 0.78, lumaShift = -0.02),  // Warm plum
            ),
        )

        // Leica Eternal: bold high-contrast modern street/fashion with cool-magenta tint
        PhotoFilter.LEICA_ETERNAL -> GradeSpec(
            exposureMul = 0.99,
            contrast = 1.24,
            midGamma = 1.05,
            toeR = 0.012, toeG = 0.008, toeB = 0.018,
            ceilR = 0.976, ceilG = 0.956, ceilB = 0.986,
            shoulderSoftness = 0.09,
            shadowTintR = 0.008, shadowTintG = -0.012, shadowTintB = 0.018,
            midTintR = 0.012, midTintG = -0.010, midTintB = 0.008,
            highTintR = 0.010, highTintG = -0.006, highTintB = 0.012,
            saturation = 1.09,
            vibrance = 0.09,
            bands = listOf(
                HueBand(0.0, 26.0, hueShiftDeg = -5.0, satMul = 1.12, lumaShift = -0.03),    // Bold crimson-magenta reds
                HueBand(28.0, 20.0, hueShiftDeg = -2.0, satMul = 0.96, lumaShift = 0.005),   // Clean editorial skin
                HueBand(56.0, 24.0, hueShiftDeg = -4.0, satMul = 0.94, lumaShift = -0.015),  // Controlled yellows
                HueBand(118.0, 38.0, hueShiftDeg = 10.0, satMul = 0.86, lumaShift = -0.04),  // Cool deep emerald greens
                HueBand(188.0, 26.0, hueShiftDeg = 8.0, satMul = 1.06, lumaShift = -0.025),  // Cool sapphire-cyan
                HueBand(222.0, 32.0, hueShiftDeg = 6.0, satMul = 1.14, lumaShift = -0.05),   // Deep dramatic indigo-blue
                HueBand(300.0, 36.0, hueShiftDeg = 0.0, satMul = 1.12, lumaShift = -0.02),   // Signature violet/magenta accent
            ),
        )

        // Leica Mono HC: dramatic chiaroscuro high-contrast black & white (red-orange optical sky darkening)
        PhotoFilter.LEICA_MONO_HC -> GradeSpec(
            isMonochrome = true,
            monoR = 0.48, monoG = 0.44, monoB = 0.08,
            exposureMul = 1.00,
            contrast = 1.48,
            midGamma = 1.04,
            toeR = 0.000, toeG = 0.000, toeB = 0.002,
            ceilR = 1.000, ceilG = 1.000, ceilB = 1.000,
            shoulderSoftness = 0.03,
            shadowTintR = -0.002, shadowTintG = -0.001, shadowTintB = 0.003,
            highTintR = 0.000, highTintG = 0.000, highTintB = 0.002,
        )
    }

    private fun build(filter: PhotoFilter): LutData {
        val total = SIZE * SIZE * SIZE
        val rgba = ByteArray(total * 4)
        val rgb = IntArray(total * 3)
        val spec = specFor(filter)
        val invMax = 1.0 / MAX_IDX

        var idx4 = 0
        var idx3 = 0
        val tmpHsl = DoubleArray(3)
        val tmpRgb = DoubleArray(3)

        for (bi in 0 until SIZE) {
            val bIn = bi * invMax
            for (gi in 0 until SIZE) {
                val gIn = gi * invMax
                for (ri in 0 until SIZE) {
                    val rIn = ri * invMax
                    if (filter == PhotoFilter.NONE) {
                        val r8 = (rIn * 255.0 + 0.5).toInt()
                        val g8 = (gIn * 255.0 + 0.5).toInt()
                        val b8 = (bIn * 255.0 + 0.5).toInt()
                        rgba[idx4++] = r8.toByte()
                        rgba[idx4++] = g8.toByte()
                        rgba[idx4++] = b8.toByte()
                        rgba[idx4++] = 0xFF.toByte()
                        rgb[idx3++] = r8
                        rgb[idx3++] = g8
                        rgb[idx3++] = b8
                        continue
                    }

                    gradePixel(rIn, gIn, bIn, spec, tmpHsl, tmpRgb)
                    val r8 = (clamp01(tmpRgb[0]) * 255.0 + 0.5).toInt()
                    val g8 = (clamp01(tmpRgb[1]) * 255.0 + 0.5).toInt()
                    val b8 = (clamp01(tmpRgb[2]) * 255.0 + 0.5).toInt()

                    rgba[idx4++] = r8.toByte()
                    rgba[idx4++] = g8.toByte()
                    rgba[idx4++] = b8.toByte()
                    rgba[idx4++] = 0xFF.toByte()
                    rgb[idx3++] = r8
                    rgb[idx3++] = g8
                    rgb[idx3++] = b8
                }
            }
        }
        return LutData(rgba, rgb)
    }

    private fun gradePixel(
        rIn: Double,
        gIn: Double,
        bIn: Double,
        spec: GradeSpec,
        hsl: DoubleArray,
        out: DoubleArray,
    ) {
        // 0. Optional optical channel-weighted monochrome mix (e.g. Fuji Acros, Leica Mono HC)
        val rSrc: Double
        val gSrc: Double
        val bSrc: Double
        if (spec.isMonochrome) {
            val m = clamp01(rIn * spec.monoR + gIn * spec.monoG + bIn * spec.monoB)
            rSrc = m
            gSrc = m
            bSrc = m
        } else {
            rSrc = rIn
            gSrc = gIn
            bSrc = bIn
        }

        // 1. Filmic tone curve per channel with independent RGB matte black lift & highlight shoulder
        var r = channelCurve(rSrc * spec.exposureMul, spec.contrast, spec.midGamma, spec.shoulderSoftness, spec.toeR, spec.ceilR)
        var g = channelCurve(gSrc * spec.exposureMul, spec.contrast, spec.midGamma, spec.shoulderSoftness, spec.toeG, spec.ceilG)
        var b = channelCurve(bSrc * spec.exposureMul, spec.contrast, spec.midGamma, spec.shoulderSoftness, spec.toeB, spec.ceilB)

        // 2. Smooth 3-way split-toning by perceptual luminance
        val luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
        val wShadow = (1.0 - smoothstep(0.0, 0.50, luma)).pow(1.45)
        val wHigh = smoothstep(0.45, 0.96, luma).pow(1.30)
        val wMid = max(0.0, 1.0 - wShadow - wHigh)

        r = clamp01(r + spec.shadowTintR * wShadow + spec.midTintR * wMid + spec.highTintR * wHigh)
        g = clamp01(g + spec.shadowTintG * wShadow + spec.midTintG * wMid + spec.highTintG * wHigh)
        b = clamp01(b + spec.shadowTintB * wShadow + spec.midTintB * wMid + spec.highTintB * wHigh)

        if (spec.isMonochrome) {
            out[0] = r
            out[1] = g
            out[2] = b
            return
        }

        // 3. Selective 7-band HSL color grading (hue shifts, selective saturation & luminance)
        rgbToHsl(r, g, b, hsl)
        var h = hsl[0]
        var s = hsl[1]
        var l = hsl[2]

        val chromaMask = smoothstep(0.04, 0.22, s) * smoothstep(0.03, 0.14, l) * (1.0 - smoothstep(0.88, 0.99, l))
        if (chromaMask > 1e-4 && spec.bands.isNotEmpty()) {
            var dHueSum = 0.0
            var satLogSum = 0.0
            var dLumaSum = 0.0
            var wTotal = 0.0

            for (band in spec.bands) {
                val dist = angularDistance(h, band.centerDeg)
                val x = dist / band.widthDeg
                if (x < 3.0) {
                    val w = exp(-0.5 * x * x)
                    dHueSum += w * band.hueShiftDeg
                    satLogSum += w * (band.satMul - 1.0)
                    dLumaSum += w * band.lumaShift
                    wTotal += w
                }
            }
            if (wTotal > 1e-5) {
                val norm = if (wTotal > 1.0) 1.0 / wTotal else 1.0
                h = (h + dHueSum * norm * chromaMask + 360.0) % 360.0
                val satFactor = 1.0 + satLogSum * norm * chromaMask
                s = clamp01(s * satFactor)
                l = clamp01(l + dLumaSum * norm * chromaMask)
            }
        }

        // 4. Global saturation + skin-aware vibrance
        if (spec.vibrance != 0.0) {
            val skinDist = angularDistance(h, 26.0) / 26.0
            val skinProtect = 1.0 - 0.55 * exp(-0.5 * skinDist * skinDist)
            val vibBoost = 1.0 + spec.vibrance * (1.0 - s) * skinProtect
            s = clamp01(s * vibBoost)
        }
        s = clamp01(s * spec.saturation)

        hslToRgb(h, s, l, out)
    }

    private fun channelCurve(
        xIn: Double,
        contrast: Double,
        midGamma: Double,
        shoulderSoftness: Double,
        toe: Double,
        ceil: Double,
    ): Double {
        var x = clamp01(xIn)
        if (shoulderSoftness > 1e-4) {
            val knee = 1.0 - shoulderSoftness * 1.4
            if (x > knee) {
                val t = (x - knee) / (1.0 - knee)
                val compressed = t / (1.0 + shoulderSoftness * 2.2 * t)
                val maxC = 1.0 / (1.0 + shoulderSoftness * 2.2)
                x = knee + (1.0 - knee) * (compressed / maxC) * (1.0 - shoulderSoftness * 0.25)
            }
        }
        if (midGamma != 1.0) {
            x = x.pow(midGamma)
        }
        if (contrast != 1.0) {
            val pivot = 0.46
            x = if (x < pivot) {
                pivot * (x / pivot).pow(contrast)
            } else {
                1.0 - (1.0 - pivot) * ((1.0 - x) / (1.0 - pivot)).pow(contrast)
            }
        }
        return clamp01(toe + (ceil - toe) * x)
    }

    private fun smoothstep(edge0: Double, edge1: Double, x: Double): Double {
        val t = clamp01((x - edge0) / (edge1 - edge0))
        return t * t * (3.0 - 2.0 * t)
    }

    private fun angularDistance(a: Double, b: Double): Double {
        val d = abs(a - b) % 360.0
        return if (d > 180.0) 360.0 - d else d
    }

    private fun clamp01(v: Double): Double = when {
        v < 0.0 -> 0.0
        v > 1.0 -> 1.0
        else -> v
    }

    private fun rgbToHsl(r: Double, g: Double, b: Double, out: DoubleArray) {
        val mx = max(r, max(g, b))
        val mn = min(r, min(g, b))
        val l = 0.5 * (mx + mn)
        val d = mx - mn
        if (d < 1e-6) {
            out[0] = 0.0
            out[1] = 0.0
            out[2] = l
            return
        }
        val s = if (l > 0.5) d / (2.0 - mx - mn) else d / (mx + mn)
        var h = when (mx) {
            r -> ((g - b) / d + (if (g < b) 6.0 else 0.0)) * 60.0
            g -> ((b - r) / d + 2.0) * 60.0
            else -> ((r - g) / d + 4.0) * 60.0
        }
        if (h < 0.0) h += 360.0
        if (h >= 360.0) h -= 360.0
        out[0] = h
        out[1] = clamp01(s)
        out[2] = clamp01(l)
    }

    private fun hslToRgb(h: Double, s: Double, l: Double, out: DoubleArray) {
        if (s < 1e-6) {
            out[0] = l
            out[1] = l
            out[2] = l
            return
        }
        val q = if (l < 0.5) l * (1.0 + s) else l + s - l * s
        val p = 2.0 * l - q
        val hk = h / 360.0
        out[0] = hue2rgb(p, q, hk + 1.0 / 3.0)
        out[1] = hue2rgb(p, q, hk)
        out[2] = hue2rgb(p, q, hk - 1.0 / 3.0)
    }

    private fun hue2rgb(p: Double, q: Double, tIn: Double): Double {
        var t = tIn
        if (t < 0.0) t += 1.0
        if (t > 1.0) t -= 1.0
        return when {
            t < 1.0 / 6.0 -> p + (q - p) * 6.0 * t
            t < 0.5 -> q
            t < 2.0 / 3.0 -> p + (q - p) * (2.0 / 3.0 - t) * 6.0
            else -> p
        }
    }
}
