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
import com.zeez.zecam.databinding.ActivityMainBinding
import com.zeez.zecam.gl.ToneTuning

/**
 * Compact live Video HDR / Tone tuning panel:
 * 6 parameter chips (Highlight, Shadow, Contrast, Saturation, Shadow NR, Detail) + Reset,
 * sharing a single unobtrusive SeekBar so 85% of the live viewfinder stays clear while tuning.
 */
class ToneTuningPanel(
    private val binding: ActivityMainBinding,
    initial: ToneTuning,
    private val onChanged: (ToneTuning) -> Unit,
) {
    enum class Param(
        val chipLabel: String,
        val fullLabel: String,
        val min: Int,
        val max: Int,
        val defaultVal: Int,
    ) {
        HIGHLIGHT("HI", "HIGHLIGHT", -100, 100, 0),
        SHADOW("SHD", "SHADOW", -100, 100, 0),
        CONTRAST("CON", "CONTRAST", -100, 100, 0),
        SATURATION("SAT", "SATURASI", -100, 100, 0),
        SHADOW_NR("NR", "SHADOW NR", 0, 100, 50),
        DETAIL("DET", "DETAIL", 0, 100, 50),
    }

    var tuning: ToneTuning = initial
        private set

    var isOpen: Boolean = false
        private set

    private var activeParam: Param = Param.HIGHLIGHT
    private val context = binding.root.context
    private val density = context.resources.displayMetrics.density
    private val accent = ContextCompat.getColor(context, R.color.accent)
    private val white = Color.WHITE
    private val mutedText = ContextCompat.getColor(context, R.color.value_auto)

    private val paramChips = HashMap<Param, TextView>(Param.entries.size)
    private lateinit var resetChip: TextView

    init {
        buildChips()
        binding.toneSlider.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar, progress: Int, fromUser: Boolean) {
                if (!fromUser) return
                val value = activeParam.min + progress
                val updated = when (activeParam) {
                    Param.HIGHLIGHT -> tuning.copy(highlight = value)
                    Param.SHADOW -> tuning.copy(shadow = value)
                    Param.CONTRAST -> tuning.copy(contrast = value)
                    Param.SATURATION -> tuning.copy(saturation = value)
                    Param.SHADOW_NR -> tuning.copy(shadowNr = value)
                    Param.DETAIL -> tuning.copy(detail = value)
                }
                if (updated != tuning) {
                    tuning = updated
                    updateSliderValueText()
                    refreshChipStyles()
                    onChanged(tuning)
                }
            }

            override fun onStartTrackingTouch(seekBar: SeekBar) = Unit
            override fun onStopTrackingTouch(seekBar: SeekBar) = Unit
        })
        syncSliderToActiveParam()
        refreshChipStyles()
    }

    fun toggle() = setOpen(!isOpen)

    fun setOpen(open: Boolean) {
        if (isOpen == open) return
        isOpen = open
        binding.tonePanel.visibility = if (open) View.VISIBLE else View.GONE
        if (open) {
            syncSliderToActiveParam()
            refreshChipStyles()
        }
    }

    fun dismiss() = setOpen(false)

    private fun currentValue(p: Param): Int = when (p) {
        Param.HIGHLIGHT -> tuning.highlight
        Param.SHADOW -> tuning.shadow
        Param.CONTRAST -> tuning.contrast
        Param.SATURATION -> tuning.saturation
        Param.SHADOW_NR -> tuning.shadowNr
        Param.DETAIL -> tuning.detail
    }

    private fun buildChips() {
        val row = binding.toneChipsRow
        row.removeAllViews()
        paramChips.clear()
        val gap = dp(6)
        val padH = dp(10)
        val padV = dp(5)

        Param.entries.forEachIndexed { index, param ->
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
                    if (index > 0) marginStart = gap
                }
                setOnClickListener {
                    performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                    activeParam = param
                    syncSliderToActiveParam()
                    refreshChipStyles()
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
                if (!tuning.isDefault) {
                    tuning = ToneTuning.DEFAULT
                    syncSliderToActiveParam()
                    refreshChipStyles()
                    onChanged(tuning)
                }
            }
        }
        row.addView(resetChip)
    }

    private fun syncSliderToActiveParam() {
        val p = activeParam
        binding.toneParamLabel.text = p.fullLabel
        binding.toneSlider.max = p.max - p.min
        binding.toneSlider.progress = (currentValue(p) - p.min).coerceIn(0, p.max - p.min)
        updateSliderValueText()
    }

    private fun updateSliderValueText() {
        val p = activeParam
        val v = currentValue(p)
        binding.toneParamValue.text = when {
            p.min < 0 && v > 0 -> "+$v"
            else -> "$v"
        }
    }

    private fun refreshChipStyles() {
        Param.entries.forEach { p ->
            val chip = paramChips[p] ?: return@forEach
            val v = currentValue(p)
            val modified = v != p.defaultVal
            val selected = p == activeParam
            chip.text = if (modified) {
                val fmt = if (p.min < 0 && v > 0) "+$v" else "$v"
                "${p.chipLabel} $fmt"
            } else {
                p.chipLabel
            }
            chip.setTextColor(when {
                selected -> Color.BLACK
                modified -> accent
                else -> white
            })
            chip.background = GradientDrawable().apply {
                cornerRadius = dp(14).toFloat()
                setColor(when {
                    selected -> accent
                    modified -> 0x44FFFFFF
                    else -> 0x33FFFFFF
                })
                if (modified && !selected) {
                    setStroke(dp(1), accent)
                }
            }
        }

        val hasChanges = !tuning.isDefault
        resetChip.alpha = if (hasChanges) 1f else 0.4f
        resetChip.setTextColor(if (hasChanges) white else mutedText)
        resetChip.background = GradientDrawable().apply {
            cornerRadius = dp(14).toFloat()
            setColor(if (hasChanges) 0x55FF4444 else 0x22FFFFFF)
        }
    }

    private fun dp(value: Int): Int = (value * density + 0.5f).toInt()
}
