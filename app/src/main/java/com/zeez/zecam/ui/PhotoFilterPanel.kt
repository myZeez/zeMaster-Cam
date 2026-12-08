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
import com.zeez.zecam.filter.PhotoFilter
import kotlin.math.roundToInt

/**
 * Compact film-filter selector with pack tabs (`CUSTOM`, `FUJI`, `LEICA`), 3-tone color swatches
 * per preset, and a live 0-100% strength slider.
 */
class PhotoFilterPanel(
    private val binding: ActivityMainBinding,
    initialFilter: PhotoFilter,
    initialStrength: Float,
    private val onPackSelected: (PhotoFilter.Pack) -> Unit,
    private val onChanged: (PhotoFilter, Float) -> Unit,
) {
    var filter: PhotoFilter = initialFilter
        private set

    var strength: Float = initialStrength.coerceIn(0f, 1f)
        private set

    var activePack: PhotoFilter.Pack = initialFilter.pack ?: PhotoFilter.Pack.CUSTOM
        private set

    var isOpen: Boolean = false
        private set

    private val context = binding.root.context
    private val density = context.resources.displayMetrics.density
    private val accent = ContextCompat.getColor(context, R.color.accent)
    private val white = Color.WHITE
    private val mutedText = ContextCompat.getColor(context, R.color.value_auto)

    private val packTabs = HashMap<PhotoFilter.Pack, TextView>(PhotoFilter.Pack.entries.size)
    private val cards = HashMap<PhotoFilter, Pair<LinearLayout, TextView>>()

    init {
        buildPackTabs()
        buildChipsForActivePack()
        binding.filterStrengthSlider.progress = (strength * 100f).roundToInt().coerceIn(0, 100)
        binding.filterStrengthSlider.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar, progress: Int, fromUser: Boolean) {
                if (!fromUser) return
                strength = (progress / 100f).coerceIn(0f, 1f)
                updateStrengthText()
                onChanged(filter, strength)
            }

            override fun onStartTrackingTouch(seekBar: SeekBar) = Unit
            override fun onStopTrackingTouch(seekBar: SeekBar) = Unit
        })
        refresh()
    }

    fun toggle() = setOpen(!isOpen)

    fun setOpen(open: Boolean) {
        if (isOpen == open) return
        isOpen = open
        if (open) {
            filter.pack?.let { ownerPack ->
                if (activePack != ownerPack) {
                    activePack = ownerPack
                    buildChipsForActivePack()
                }
            }
            onPackSelected(activePack)
        }
        binding.filterPanel.visibility = if (open) View.VISIBLE else View.GONE
        refresh()
    }

    fun dismiss() = setOpen(false)

    private fun buildPackTabs() {
        val container = binding.filterPackTabs
        container.removeAllViews()
        packTabs.clear()
        val gap = dp(6)
        val padH = dp(12)
        val padV = dp(4)

        PhotoFilter.Pack.entries.forEachIndexed { index, pack ->
            val tab = TextView(context).apply {
                textSize = 11f
                typeface = Typeface.DEFAULT_BOLD
                letterSpacing = 0.06f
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
                    selectPack(pack)
                }
            }
            container.addView(tab)
            packTabs[pack] = tab
        }
    }

    private fun selectPack(pack: PhotoFilter.Pack) {
        if (activePack == pack) return
        activePack = pack
        buildChipsForActivePack()
        binding.filterScroll.scrollTo(0, 0)
        onPackSelected(pack)
        refresh()
    }

    private fun buildChipsForActivePack() {
        val row = binding.filterChipsRow
        row.removeAllViews()
        cards.clear()

        val gap = dp(6)
        val padH = dp(8)
        val padV = dp(6)
        val swatchW = dp(13)
        val swatchH = dp(10)
        val swatchGap = dp(2)

        // Always keep ASLI first in every pack so turning filters off is always 1 tap away.
        val presets = buildList {
            add(PhotoFilter.NONE)
            addAll(activePack.filters())
        }

        presets.forEachIndexed { index, preset ->
            val card = LinearLayout(context).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.CENTER_HORIZONTAL
                minimumWidth = dp(62)
                setPadding(padH, padV, padH, padV)
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                ).apply {
                    if (index > 0) marginStart = gap
                }
                setOnClickListener {
                    performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                    select(preset)
                }
            }

            val swatchRow = LinearLayout(context).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER
            }
            preset.swatches.forEachIndexed { i, argb ->
                val dot = View(context).apply {
                    layoutParams = LinearLayout.LayoutParams(swatchW, swatchH).apply {
                        if (i > 0) marginStart = swatchGap
                    }
                    background = GradientDrawable().apply {
                        shape = GradientDrawable.RECTANGLE
                        cornerRadius = dp(3).toFloat()
                        setColor(argb)
                        setStroke(dp(1), 0x44FFFFFF)
                    }
                }
                swatchRow.addView(dot)
            }

            val label = TextView(context).apply {
                setText(preset.labelRes)
                textSize = 10f
                typeface = Typeface.DEFAULT_BOLD
                gravity = Gravity.CENTER
                maxLines = 1
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                ).apply {
                    topMargin = dp(4)
                }
            }

            card.addView(swatchRow)
            card.addView(label)
            row.addView(card)
            cards[preset] = card to label
        }
    }

    private fun select(preset: PhotoFilter) {
        if (filter == preset) return
        filter = preset
        if (preset != PhotoFilter.NONE && strength <= 0.01f) {
            strength = 1f
            binding.filterStrengthSlider.progress = 100
        }
        refresh()
        onChanged(filter, strength)
    }

    private fun refresh() {
        val tabRadius = dp(14).toFloat()
        packTabs.forEach { (pack, tab) ->
            val selected = pack == activePack
            val ownsActiveFilter = filter != PhotoFilter.NONE && filter.pack == pack
            val baseLabel = context.getString(pack.labelRes)
            tab.text = if (ownsActiveFilter) "$baseLabel •" else baseLabel
            tab.background = GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = tabRadius
                setColor(if (selected) 0x33FFC107 else 0x33181818)
                setStroke(
                    dp(if (selected) 1.2f else 0.8f),
                    if (selected) accent else 0x33FFFFFF,
                )
            }
            tab.setTextColor(if (selected) accent else if (ownsActiveFilter) white else mutedText)
        }

        val cardRadius = dp(10).toFloat()
        cards.forEach { (preset, pair) ->
            val (card, label) = pair
            val selected = preset == filter
            card.background = GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = cardRadius
                setColor(if (selected) 0x38FFC107 else 0x55181818)
                setStroke(
                    dp(if (selected) 1.5f else 1f),
                    if (selected) accent else 0x33FFFFFF,
                )
            }
            label.setTextColor(if (selected) accent else if (preset == PhotoFilter.NONE) mutedText else white)
        }

        binding.filterStrengthRow.visibility =
            if (isOpen && filter != PhotoFilter.NONE) View.VISIBLE else View.GONE
        updateStrengthText()
    }

    private fun updateStrengthText() {
        val pct = (strength * 100f).roundToInt().coerceIn(0, 100)
        binding.filterStrengthValue.text = context.getString(R.string.filter_strength_pct, pct)
    }

    private fun dp(value: Int): Int = (value * density).roundToInt()
    private fun dp(value: Float): Int = (value * density).roundToInt().coerceAtLeast(1)
}
