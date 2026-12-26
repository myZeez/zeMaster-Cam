package com.zeez.zecam.ui

import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.View
import android.widget.LinearLayout
import android.widget.SeekBar
import android.widget.TextView
import androidx.core.content.ContextCompat
import com.zeez.zecam.R
import com.zeez.zecam.audio.AudioTuning
import com.zeez.zecam.databinding.ActivityMainBinding

/**
 * Compact live Video Sound Enhancement panel (`MIC`):
 *  - Row 1: Mode selector (`OFF` | `INDOOR` | `OUTDOOR`)
 *  - Row 2 (when active): Parameter chips (`NR LEVEL` | `BASS` | `VOCAL POP` | `RESET`)
 *  - Row 3 (when active): Single unobtrusive SeekBar matching `ToneTuningPanel` style.
 */
class AudioEnhancerPanel(
    private val binding: ActivityMainBinding,
    initial: AudioTuning,
    private val onChanged: (AudioTuning) -> Unit,
) {
    enum class Param(
        val chipLabel: String,
        val fullLabel: String,
        val min: Int,
        val max: Int,
        val defaultVal: Int,
    ) {
        NR_LEVEL("NR", "NR LEVEL", 0, 100, AudioTuning.DEFAULT_NR),
        BASS("BASS", "WARM BASS", -100, 100, 0),
        VOCAL_POP("POP", "VOCAL POP", -100, 100, 0),
    }

    var tuning: AudioTuning = initial
        private set

    var isOpen: Boolean = false
        private set

    private var activeParam: Param = Param.NR_LEVEL
    private val context = binding.root.context
    private val density = context.resources.displayMetrics.density
    private val accent = ContextCompat.getColor(context, R.color.accent)
    private val white = Color.WHITE
    private val mutedText = ContextCompat.getColor(context, R.color.value_auto)

    private val modeChips = HashMap<AudioTuning.Mode, TextView>(AudioTuning.Mode.entries.size)
    private val paramChips = HashMap<Param, TextView>(Param.entries.size)
    private lateinit var resetChip: TextView

    init {
        buildModeChips()
        buildParamChips()
        binding.audioSlider.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar, progress: Int, fromUser: Boolean) {
                if (!fromUser) return
                val value = activeParam.min + progress
                val updated = when (activeParam) {
                    Param.NR_LEVEL -> tuning.copy(nrLevel = value)
                    Param.BASS -> tuning.copy(bass = value)
                    Param.VOCAL_POP -> tuning.copy(vocalPop = value)
                }
                if (updated != tuning) {
                    tuning = updated
                    updateSliderValueText()
                    refreshStyles()
                    onChanged(tuning)
                }
            }

            override fun onStartTrackingTouch(seekBar: SeekBar) = Unit
            override fun onStopTrackingTouch(seekBar: SeekBar) = Unit
        })
        syncSliderToActiveParam()
        refreshStyles()
    }

    fun toggle() = setOpen(!isOpen)

    fun setOpen(open: Boolean) {
        if (isOpen == open) return
        isOpen = open
        binding.audioPanel.visibility = if (open) View.VISIBLE else View.GONE
        if (open) {
            syncSliderToActiveParam()
            refreshStyles()
        }
    }

    fun dismiss() = setOpen(false)

    private fun currentValue(p: Param): Int = when (p) {
        Param.NR_LEVEL -> tuning.nrLevel
        Param.BASS -> tuning.bass
        Param.VOCAL_POP -> tuning.vocalPop
    }

    private fun buildModeChips() {
        val row = binding.audioModeRow
        row.removeAllViews()
        modeChips.clear()
        val gap = dp(8)
        val padH = dp(14)
        val padV = dp(6)

        val labels = mapOf(
            AudioTuning.Mode.OFF to context.getString(R.string.audio_mode_off),
            AudioTuning.Mode.INDOOR to context.getString(R.string.audio_mode_indoor),
            AudioTuning.Mode.OUTDOOR to context.getString(R.string.audio_mode_outdoor),
        )
        AudioTuning.Mode.entries.forEachIndexed { idx, mode ->
            val chip = TextView(context).apply {
                text = labels[mode]
                textSize = 11f
                typeface = Typeface.DEFAULT_BOLD
                letterSpacing = 0.05f
                gravity = Gravity.CENTER
                setPadding(padH, padV, padH, padV)
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                ).apply {
                    if (idx > 0) marginStart = gap
                }
                setOnClickListener {
                    performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                    if (tuning.mode != mode) {
                        tuning = tuning.copy(mode = mode)
                        // Default to NR LEVEL when switching to Outdoor, VOCAL POP when Indoor.
                        activeParam = if (mode == AudioTuning.Mode.OUTDOOR) Param.NR_LEVEL else Param.VOCAL_POP
                        syncSliderToActiveParam()
                        refreshStyles()
                        onChanged(tuning)
                    }
                }
            }
            row.addView(chip)
            modeChips[mode] = chip
        }
    }

    private fun buildParamChips() {
        val row = binding.audioChipsRow
        row.removeAllViews()
        paramChips.clear()
        val gap = dp(6)
        val padH = dp(10)
        val padV = dp(5)

        Param.entries.forEachIndexed { idx, param ->
            val chip = TextView(context).apply {
                textSize = 11f
                typeface = Typeface.DEFAULT_BOLD
                letterSpacing = 0.04f
                gravity = Gravity.CENTER
                setPadding(padH, padV, padH, padV)
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                ).apply {
                    if (idx > 0) marginStart = gap
                }
                setOnClickListener {
                    performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                    activeParam = param
                    syncSliderToActiveParam()
                    refreshStyles()
                }
            }
            row.addView(chip)
            paramChips[param] = chip
        }

        resetChip = TextView(context).apply {
            text = context.getString(R.string.tone_reset)
            textSize = 11f
            typeface = Typeface.DEFAULT_BOLD
            letterSpacing = 0.04f
            gravity = Gravity.CENTER
            setPadding(padH, padV, padH, padV)
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply {
                marginStart = dp(10)
            }
            setOnClickListener {
                performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                if (!tuning.isDefaultSliders) {
                    tuning = tuning.resetSliders()
                    syncSliderToActiveParam()
                    refreshStyles()
                    onChanged(tuning)
                }
            }
        }
        row.addView(resetChip)
    }

    private fun syncSliderToActiveParam() {
        val p = activeParam
        binding.audioParamLabel.text = p.fullLabel
        binding.audioSlider.max = p.max - p.min
        binding.audioSlider.progress = (currentValue(p) - p.min).coerceIn(0, p.max - p.min)
        updateSliderValueText()
    }

    private fun updateSliderValueText() {
        val p = activeParam
        val v = currentValue(p)
        binding.audioParamValue.text = when {
            p == Param.NR_LEVEL -> "$v%"
            v > 0 -> "+$v"
            else -> "$v"
        }
    }

    private fun refreshStyles() {
        val enabled = tuning.isEnabled
        binding.audioParamsContainer.visibility = if (enabled) View.VISIBLE else View.GONE

        modeChips.forEach { (mode, chip) ->
            val selected = mode == tuning.mode
            chip.background = pillDrawable(selected, hasDot = false)
            chip.setTextColor(if (selected) Color.BLACK else white)
        }

        paramChips.forEach { (param, chip) ->
            val selected = param == activeParam
            val modified = currentValue(param) != param.defaultVal
            chip.text = if (modified) "${param.chipLabel}•" else param.chipLabel
            chip.background = pillDrawable(selected, modified)
            chip.setTextColor(if (selected) Color.BLACK else if (modified) accent else white)
        }

        resetChip.background = pillDrawable(selected = false, hasDot = false)
        resetChip.setTextColor(if (tuning.isDefaultSliders) mutedText else white)
        resetChip.alpha = if (tuning.isDefaultSliders) 0.45f else 1f
    }

    private fun pillDrawable(selected: Boolean, hasDot: Boolean): GradientDrawable =
        GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = dp(14).toFloat()
            if (selected) {
                setColor(accent)
            } else {
                setColor(Color.argb(115, 18, 18, 18))
                setStroke(
                    dp(1),
                    if (hasDot) Color.argb(190, 255, 200, 45) else Color.argb(110, 255, 255, 255),
                )
            }
        }

    private fun dp(value: Int): Int = (value * density).toInt()
}
