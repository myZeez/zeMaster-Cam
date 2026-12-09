package com.zeez.zecam.gl

import android.content.SharedPreferences

/**
 * Live user-adjustable 8-bit Video HDR / Tone tuning parameters.
 * All adjustments are applied in real time on the GPU shader (plus sensor ETTR highlight bias)
 * with zero camera session restarts.
 *
 * Ranges:
 * - [highlight]: -100..+100 (0 = default; + pulls highlights deeper & boosts cloud/sun detail)
 * - [shadow]:    -100..+100 (0 = default; + lifts shadows & backlit faces, - deepens blacks)
 * - [contrast]:  -100..+100 (0 = default; + punchier contrast, - softer/flatter contrast)
 * - [saturation]:-100..+100 (0 = default; + richer colors, - calmer colors, hue-locked)
 * - [shadowNr]:     0..100  (50 = default balanced shadow NR; 0 = off/raw grain, 100 = strong)
 * - [detail]:       0..100  (50 = default balanced detail/micro-contrast; 0 = soft, 100 = crisp)
 */
data class ToneTuning(
    val highlight: Int = 0,
    val shadow: Int = 0,
    val contrast: Int = 0,
    val saturation: Int = 0,
    val shadowNr: Int = 50,
    val detail: Int = 50,
) {
    /** Normalized -1f..+1f highlight hold adjustment. */
    val hiAdj: Float get() = (highlight.coerceIn(-100, 100)) / 100f

    /** Normalized -1f..+1f shadow lift adjustment. */
    val shdAdj: Float get() = (shadow.coerceIn(-100, 100)) / 100f

    /** Normalized -1f..+1f contrast adjustment. */
    val conAdj: Float get() = (contrast.coerceIn(-100, 100)) / 100f

    /** Normalized -1f..+1f saturation adjustment. */
    val satAdj: Float get() = (saturation.coerceIn(-100, 100)) / 100f

    /** 0f..2f multiplier for pre-lift shadow chroma/luma NR (1.0f at 50). */
    val nrScale: Float get() = (shadowNr.coerceIn(0, 100)) / 50f

    /** 0f..2f multiplier for detail RCAS & local highlight micro-contrast (1.0f at 50). */
    val detScale: Float get() = (detail.coerceIn(0, 100)) / 50f

    val isDefault: Boolean
        get() = highlight == 0 && shadow == 0 && contrast == 0 &&
            saturation == 0 && shadowNr == 50 && detail == 50

    fun saveTo(prefs: SharedPreferences) {
        prefs.edit()
            .putInt(KEY_HI, highlight)
            .putInt(KEY_SHD, shadow)
            .putInt(KEY_CON, contrast)
            .putInt(KEY_SAT, saturation)
            .putInt(KEY_NR, shadowNr)
            .putInt(KEY_DET, detail)
            .apply()
    }

    companion object {
        val DEFAULT = ToneTuning()

        private const val KEY_HI = "tone_hi"
        private const val KEY_SHD = "tone_shd"
        private const val KEY_CON = "tone_con"
        private const val KEY_SAT = "tone_sat"
        private const val KEY_NR = "tone_nr"
        private const val KEY_DET = "tone_det"

        fun loadFrom(prefs: SharedPreferences): ToneTuning = ToneTuning(
            highlight = prefs.getInt(KEY_HI, 0).coerceIn(-100, 100),
            shadow = prefs.getInt(KEY_SHD, 0).coerceIn(-100, 100),
            contrast = prefs.getInt(KEY_CON, 0).coerceIn(-100, 100),
            saturation = prefs.getInt(KEY_SAT, 0).coerceIn(-100, 100),
            shadowNr = prefs.getInt(KEY_NR, 50).coerceIn(0, 100),
            detail = prefs.getInt(KEY_DET, 50).coerceIn(0, 100),
        )
    }
}
