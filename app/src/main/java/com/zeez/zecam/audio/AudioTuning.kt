package com.zeez.zecam.audio

import android.content.SharedPreferences
import androidx.core.content.edit

/**
 * Live real-time sound enhancement settings for Video mode:
 *  - [Mode.OFF]: pure untouched microphone audio (100% bypass).
 *  - [Mode.INDOOR]: vocal-focused studio chain (gentle transparent NR, warm bass, mud cut,
 *    vocal pop presence, smooth soft-knee compressor & brickwall limiter).
 *  - [Mode.OUTDOOR]: adaptive multiband noise reduction with natural ambience floor (zero
 *    robotic/underwater artifacts) + wind low-cut + speech-protected vocal pop enhancement.
 */
data class AudioTuning(
    val mode: Mode = Mode.OFF,
    /** Noise reduction strength 0..100 (default 55). Never cuts ambience to unnatural 0% vacuum. */
    val nrLevel: Int = 55,
    /** Warm bass / chest body trim -100..+100 (0 = balanced preset default). */
    val bass: Int = 0,
    /** Vocal presence / pop clarity trim -100..+100 (0 = balanced preset default). */
    val vocalPop: Int = 0,
) {
    enum class Mode(val prefKey: String, val chipLabel: String) {
        OFF("off", "MIC"),
        INDOOR("indoor", "MIC·IN"),
        OUTDOOR("outdoor", "MIC·OUT");

        companion object {
            fun fromKey(key: String?): Mode =
                entries.firstOrNull { it.prefKey == key } ?: OFF
        }
    }

    val isEnabled: Boolean get() = mode != Mode.OFF
    val isDefaultSliders: Boolean get() = nrLevel == DEFAULT_NR && bass == 0 && vocalPop == 0

    val nrNorm: Float get() = (nrLevel.coerceIn(0, 100)) / 100f
    val bassAdj: Float get() = (bass.coerceIn(-100, 100)) / 100f
    val vocalAdj: Float get() = (vocalPop.coerceIn(-100, 100)) / 100f

    fun resetSliders(): AudioTuning = copy(nrLevel = DEFAULT_NR, bass = 0, vocalPop = 0)

    fun saveTo(prefs: SharedPreferences) {
        prefs.edit {
            putString(KEY_MODE, mode.prefKey)
            putInt(KEY_NR, nrLevel.coerceIn(0, 100))
            putInt(KEY_BASS, bass.coerceIn(-100, 100))
            putInt(KEY_VOCAL, vocalPop.coerceIn(-100, 100))
        }
    }

    companion object {
        const val DEFAULT_NR = 55
        val DEFAULT = AudioTuning()

        private const val KEY_MODE = "audio_enh_mode"
        private const val KEY_NR = "audio_enh_nr"
        private const val KEY_BASS = "audio_enh_bass"
        private const val KEY_VOCAL = "audio_enh_vocal"

        fun loadFrom(prefs: SharedPreferences): AudioTuning = AudioTuning(
            mode = Mode.fromKey(prefs.getString(KEY_MODE, null)),
            nrLevel = prefs.getInt(KEY_NR, DEFAULT_NR).coerceIn(0, 100),
            bass = prefs.getInt(KEY_BASS, 0).coerceIn(-100, 100),
            vocalPop = prefs.getInt(KEY_VOCAL, 0).coerceIn(-100, 100),
        )
    }
}
