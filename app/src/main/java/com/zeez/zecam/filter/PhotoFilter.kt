package com.zeez.zecam.filter

import androidx.annotation.StringRes
import com.zeez.zecam.R

/**
 * Curated film-inspired photo color tones grouped into selectable packs:
 *  - [Pack.CUSTOM]: 4 custom tones extracted from user reference photos
 *  - [Pack.FUJI]: 6 iconic Fujifilm Film Simulations
 *  - [Pack.LEICA]: 6 iconic Leica Looks color & monochrome profiles
 *
 * Each preset compiles into a 33x33x33 3D LUT ([PhotoFilterLut]) shared identically by
 * both the real-time OpenGL ES 3.0 viewfinder and full-resolution JPEG/HDR/MFNR capture.
 */
enum class PhotoFilter(
    val prefKey: String,
    val pack: Pack?,
    @param:StringRes val labelRes: Int,
    val description: String,
    /** Three ARGB tone swatches (shadow, midtone/accent, highlight) displayed in the filter bar. */
    val swatches: IntArray,
) {
    NONE(
        prefKey = "none",
        pack = null,
        labelRes = R.string.filter_none,
        description = "Asli",
        swatches = intArrayOf(0xFF424242.toInt(), 0xFF9E9E9E.toInt(), 0xFFEEEEEE.toInt()),
    ),

    // ── Pack: CUSTOM (4 tones extracted from reference photos) ─────────────────────────────
    AMBER(
        prefKey = "amber",
        pack = Pack.CUSTOM,
        labelRes = R.string.filter_amber,
        description = "Amber Film",
        swatches = intArrayOf(0xFF3A291C.toInt(), 0xFF8A9AA8.toInt(), 0xFFD9B89C.toInt()),
    ),
    VINYL(
        prefKey = "vinyl",
        pack = Pack.CUSTOM,
        labelRes = R.string.filter_vinyl,
        description = "Vinyl Cine",
        swatches = intArrayOf(0xFF282B28.toInt(), 0xFF3D7D82.toInt(), 0xFFB84336.toInt()),
    ),
    IVORY(
        prefKey = "ivory",
        pack = Pack.CUSTOM,
        labelRes = R.string.filter_ivory,
        description = "Ivory Sky",
        swatches = intArrayOf(0xFF343318.toInt(), 0xFF3A6294.toInt(), 0xFFF5E6DC.toInt()),
    ),
    MEADOW(
        prefKey = "meadow",
        pack = Pack.CUSTOM,
        labelRes = R.string.filter_meadow,
        description = "Meadow Sun",
        swatches = intArrayOf(0xFF474814.toInt(), 0xFF9E8A32.toInt(), 0xFF2986CC.toInt()),
    ),

    // ── Pack: FUJI (Fujifilm Film Simulations) ─────────────────────────────────────────────
    FUJI_CLASSIC_CHROME(
        prefKey = "fuji_classic_chrome",
        pack = Pack.FUJI,
        labelRes = R.string.filter_fuji_chrome,
        description = "Fuji Classic Chrome",
        swatches = intArrayOf(0xFF212B2F.toInt(), 0xFF4C7C85.toInt(), 0xFFCDB9A2.toInt()),
    ),
    FUJI_CLASSIC_NEG(
        prefKey = "fuji_classic_neg",
        pack = Pack.FUJI,
        labelRes = R.string.filter_fuji_cneg,
        description = "Fuji Classic Neg",
        swatches = intArrayOf(0xFF162C2E.toInt(), 0xFFD45242.toInt(), 0xFFE9CFAF.toInt()),
    ),
    FUJI_REALA_ACE(
        prefKey = "fuji_reala_ace",
        pack = Pack.FUJI,
        labelRes = R.string.filter_fuji_reala,
        description = "Fuji Reala Ace",
        swatches = intArrayOf(0xFF2A2E33.toInt(), 0xFF3C6BB0.toInt(), 0xFFF2EAE2.toInt()),
    ),
    FUJI_NOSTALGIC_NEG(
        prefKey = "fuji_nostalgic_neg",
        pack = Pack.FUJI,
        labelRes = R.string.filter_fuji_nostalgic,
        description = "Fuji Nostalgic Neg",
        swatches = intArrayOf(0xFF38271B.toInt(), 0xFFC77B3A.toInt(), 0xFFF4DEC0.toInt()),
    ),
    FUJI_ETERNA(
        prefKey = "fuji_eterna",
        pack = Pack.FUJI,
        labelRes = R.string.filter_fuji_eterna,
        description = "Fuji Eterna",
        swatches = intArrayOf(0xFF2F3538.toInt(), 0xFF6B8082.toInt(), 0xFFD8D5CC.toInt()),
    ),
    FUJI_ACROS(
        prefKey = "fuji_acros",
        pack = Pack.FUJI,
        labelRes = R.string.filter_fuji_acros,
        description = "Fuji Acros",
        swatches = intArrayOf(0xFF121315.toInt(), 0xFF7B7E82.toInt(), 0xFFEAECEF.toInt()),
    ),

    // ── Pack: LEICA (Leica Looks) ──────────────────────────────────────────────────────────
    LEICA_AUTHENTIC(
        prefKey = "leica_authentic",
        pack = Pack.LEICA,
        labelRes = R.string.filter_leica_auth,
        description = "Leica Authentic",
        swatches = intArrayOf(0xFF1E1E1D.toInt(), 0xFF6F6A5F.toInt(), 0xFFE6DED4.toInt()),
    ),
    LEICA_VIBRANT(
        prefKey = "leica_vibrant",
        pack = Pack.LEICA,
        labelRes = R.string.filter_leica_vibrant,
        description = "Leica Vibrant",
        swatches = intArrayOf(0xFF1C232B.toInt(), 0xFF2F7EC4.toInt(), 0xFFE86A42.toInt()),
    ),
    LEICA_CLASSIC(
        prefKey = "leica_classic",
        pack = Pack.LEICA,
        labelRes = R.string.filter_leica_classic,
        description = "Leica Classic",
        swatches = intArrayOf(0xFF2D2824.toInt(), 0xFF8C7B68.toInt(), 0xFFDFD3C3.toInt()),
    ),
    LEICA_BRASS(
        prefKey = "leica_brass",
        pack = Pack.LEICA,
        labelRes = R.string.filter_leica_brass,
        description = "Leica Brass",
        swatches = intArrayOf(0xFF332613.toInt(), 0xFFB88A38.toInt(), 0xFFF2DEB0.toInt()),
    ),
    LEICA_ETERNAL(
        prefKey = "leica_eternal",
        pack = Pack.LEICA,
        labelRes = R.string.filter_leica_eternal,
        description = "Leica Eternal",
        swatches = intArrayOf(0xFF1B1626.toInt(), 0xFF7E4A7A.toInt(), 0xFFD9C6DE.toInt()),
    ),
    LEICA_MONO_HC(
        prefKey = "leica_mono_hc",
        pack = Pack.LEICA,
        labelRes = R.string.filter_leica_mono,
        description = "Leica Mono HC",
        swatches = intArrayOf(0xFF060607.toInt(), 0xFF5A5C60.toInt(), 0xFFFAFAFC.toInt()),
    );

    enum class Pack(@param:StringRes val labelRes: Int) {
        CUSTOM(R.string.filter_pack_custom),
        FUJI(R.string.filter_pack_fuji),
        LEICA(R.string.filter_pack_leica);

        fun filters(): List<PhotoFilter> = PhotoFilter.entries.filter { it.pack == this }
    }

    companion object {
        fun fromPrefKey(key: String?): PhotoFilter =
            entries.firstOrNull { it.prefKey == key } ?: NONE
    }
}
