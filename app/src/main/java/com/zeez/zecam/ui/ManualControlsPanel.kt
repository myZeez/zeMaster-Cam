package com.zeez.zecam.ui

import android.graphics.Typeface
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.style.ForegroundColorSpan
import android.text.style.RelativeSizeSpan
import android.text.style.StyleSpan
import android.view.View
import android.widget.SeekBar
import android.widget.TextView
import androidx.core.content.ContextCompat
import com.zeez.zecam.R
import com.zeez.zecam.camera.CameraCapabilities
import com.zeez.zecam.camera.CameraController.LiveValues
import com.zeez.zecam.camera.ManualSettings
import com.zeez.zecam.camera.WhiteBalance
import com.zeez.zecam.databinding.ActivityMainBinding
import kotlin.math.roundToInt

/**
 * Pro-camera style controls: a row of parameter chips and one shared slider for whichever
 * chip is selected. Dragging the slider switches that parameter to manual, seeded from the
 * value the camera's auto mode was using a moment ago. NR and edge chips cycle on tap.
 */
class ManualControlsPanel(
    private val binding: ActivityMainBinding,
    initialNrMode: Int = ManualSettings.NR_AUTO,
    initialEdgeMode: Int = android.hardware.camera2.CameraMetadata.EDGE_MODE_HIGH_QUALITY,
    private val onProcessingSaved: (nrMode: Int, edgeMode: Int) -> Unit = { _, _ -> },
    private val onSettingsChanged: (ManualSettings) -> Unit,
) {

    private enum class Param(val label: String, val cycles: Boolean = false) {
        ISO("ISO"), SHUTTER("S"), EV("EV"), WB("WB"), FOCUS("F"), NR("NR", true), EDGE("SHARP", true)
    }

    private var preferredNrMode = initialNrMode
    private var preferredEdgeMode = initialEdgeMode

    var settings = ManualSettings(
        noiseReductionMode = initialNrMode,
        edgeMode = initialEdgeMode,
    )
        private set

    /** Invoked when a manual parameter slider opens so sibling panels (e.g. filters) can collapse. */
    var onSliderOpened: (() -> Unit)? = null

    private var caps: CameraCapabilities? = null
    private var live: LiveValues? = null
    private var selected: Param? = null
    private var isoSteps = IntArray(0)
    private var shutterSteps = LongArray(0)
    private var maxExposureNs: Long? = null

    private val context = binding.root.context
    private val accent = ContextCompat.getColor(context, R.color.accent)
    private val autoColor = ContextCompat.getColor(context, R.color.value_auto)
    private val white = ContextCompat.getColor(context, android.R.color.white)

    private val chips: Map<Param, TextView> = mapOf(
        Param.ISO to binding.isoChip,
        Param.SHUTTER to binding.shutterChip,
        Param.EV to binding.evChip,
        Param.WB to binding.wbChip,
        Param.FOCUS to binding.focusChip,
        Param.NR to binding.nrChip,
        Param.EDGE to binding.edgeChip,
    )
    private val lastChipState = HashMap<Param, String>(Param.entries.size)

    init {
        chips.forEach { (param, chip) ->
            chip.setOnClickListener {
                if (param.cycles) {
                    cycleMode(param)
                } else {
                    selected = if (selected == param) null else param
                    if (selected != null) onSliderOpened?.invoke()
                    refresh()
                }
            }
        }
        binding.autoButton.setOnClickListener { toggleAuto() }
        binding.valueSlider.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar, progress: Int, fromUser: Boolean) {
                if (fromUser) onSliderMoved(progress)
            }

            override fun onStartTrackingTouch(seekBar: SeekBar) = Unit
            override fun onStopTrackingTouch(seekBar: SeekBar) = Unit
        })
    }

    fun bind(capabilities: CameraCapabilities) {
        caps = capabilities
        isoSteps = capabilities.isoRange?.let(ControlScales::isoSteps) ?: IntArray(0)
        rebuildShutterSteps()
        settings = settings.copy(
            noiseReductionMode = if (preferredNrMode == ManualSettings.NR_AUTO) {
                ManualSettings.NR_AUTO
            } else {
                coerceMode(preferredNrMode, capabilities.noiseReductionModes)
            },
            edgeMode = coerceMode(preferredEdgeMode, capabilities.edgeModes),
            evSteps = capabilities.evRange?.let { settings.evSteps.coerceIn(it.lower, it.upper) } ?: 0,
        )
        setChipEnabled(Param.ISO, capabilities.manualExposure)
        setChipEnabled(Param.SHUTTER, capabilities.manualExposure)
        setChipEnabled(Param.WB, capabilities.manualWhiteBalance)
        setChipEnabled(Param.FOCUS, capabilities.manualFocus)
        setChipEnabled(Param.NR, capabilities.noiseReductionModes.size > 1)
        setChipEnabled(Param.EDGE, capabilities.edgeModes.size > 1)
        refresh()
    }

    /** Video can't expose longer than one frame, so cap the shutter scale (null = no cap). */
    fun setMaxExposure(maxNs: Long?) {
        maxExposureNs = maxNs
        rebuildShutterSteps()
        if (maxNs != null && !settings.exposureAuto && settings.exposureNs > maxNs && shutterSteps.isNotEmpty()) {
            settings = settings.copy(exposureNs = shutterSteps.last())
            onSettingsChanged(settings)
        }
        refresh()
    }

    /** Collapses the active manual slider if open. */
    fun dismissSlider() {
        if (selected != null) {
            selected = null
            refresh()
        }
    }

    fun onLiveValues(values: LiveValues) {
        live = values
        refreshChips()
        val param = selected
        if (param != null && isAuto(param)) refreshSlider()
    }

    private fun rebuildShutterSteps() {
        val all = caps?.exposureRangeNs?.let(ControlScales::shutterSteps) ?: LongArray(0)
        val max = maxExposureNs
        val capped = if (max == null) all else all.filter { it <= max }.toLongArray()
        shutterSteps = if (capped.isEmpty()) all else capped
    }

    private fun coerceMode(mode: Int, available: IntArray) =
        if (mode in available || available.isEmpty()) mode else available.last()

    private fun cycleMode(param: Param) {
        val c = caps ?: return
        when (param) {
            Param.NR -> {
                val nextNr = next(
                    settings.noiseReductionMode,
                    intArrayOf(ManualSettings.NR_AUTO) + c.noiseReductionModes,
                )
                preferredNrMode = nextNr
                settings = settings.copy(noiseReductionMode = nextNr)
            }
            Param.EDGE -> {
                val nextEdge = next(settings.edgeMode, c.edgeModes)
                preferredEdgeMode = nextEdge
                settings = settings.copy(edgeMode = nextEdge)
            }
            else -> return
        }
        onProcessingSaved(preferredNrMode, preferredEdgeMode)
        commit()
    }

    private fun next(current: Int, modes: IntArray): Int {
        if (modes.isEmpty()) return current
        return modes[(modes.indexOf(current) + 1) % modes.size]
    }

    private fun setChipEnabled(param: Param, enabled: Boolean) {
        val chip = chips.getValue(param)
        chip.isEnabled = enabled
        chip.alpha = if (enabled) 1f else 0.35f
        if (!enabled && selected == param) selected = null
    }

    private fun isAuto(param: Param) = when (param) {
        Param.ISO, Param.SHUTTER -> settings.exposureAuto
        Param.WB -> settings.wbAuto
        Param.FOCUS -> settings.focusAuto
        Param.EV, Param.NR, Param.EDGE -> false
    }

    private fun toggleAuto() {
        val param = selected ?: return
        val s = settings
        settings = when (param) {
            Param.ISO, Param.SHUTTER ->
                if (s.exposureAuto) seededExposure(s) else s.copy(exposureAuto = true)
            Param.WB ->
                if (s.wbAuto) seededWhiteBalance(s) else s.copy(wbAuto = true)
            Param.FOCUS ->
                if (s.focusAuto) seededFocus(s) else s.copy(focusAuto = true)
            // For EV the AUTO button means "no compensation".
            Param.EV -> s.copy(evSteps = 0)
            Param.NR, Param.EDGE -> return
        }
        commit()
    }

    private fun onSliderMoved(progress: Int) {
        val c = caps ?: return
        val s = settings
        settings = when (selected ?: return) {
            Param.ISO -> seededExposure(s).copy(iso = isoSteps[progress])
            Param.SHUTTER -> seededExposure(s).copy(exposureNs = shutterSteps[progress])
            Param.WB -> s.copy(
                wbAuto = false,
                wbKelvin = WhiteBalance.MIN_KELVIN + progress * ControlScales.KELVIN_STEP,
            )
            Param.FOCUS -> s.copy(
                focusAuto = false,
                focusDiopters = c.minFocusDiopters * (1f - progress / ControlScales.FOCUS_STEPS.toFloat()),
            )
            Param.EV -> s.copy(evSteps = (c.evRange ?: return).lower + progress)
            Param.NR, Param.EDGE -> return
        }
        commit()
    }

    // Camera2 turns AE off for ISO and shutter together, so when one goes manual the other
    // starts from whatever auto-exposure had chosen.
    private fun seededExposure(s: ManualSettings): ManualSettings {
        if (!s.exposureAuto) return s
        val l = live
        return s.copy(
            exposureAuto = false,
            iso = l?.iso?.let { isoSteps[ControlScales.nearestIndex(isoSteps, it)] } ?: s.iso,
            exposureNs = l?.exposureNs?.let { shutterSteps[ControlScales.nearestIndex(shutterSteps, it)] }
                ?: s.exposureNs.coerceAtMost(maxExposureNs ?: Long.MAX_VALUE),
        )
    }

    private fun seededWhiteBalance(s: ManualSettings) =
        s.copy(wbAuto = false, wbKelvin = live?.kelvin ?: s.wbKelvin)

    private fun seededFocus(s: ManualSettings) = s.copy(
        focusAuto = false,
        focusDiopters = (live?.focusDiopters ?: s.focusDiopters).coerceIn(0f, caps?.minFocusDiopters ?: 0f),
    )

    private fun commit() {
        refresh()
        onSettingsChanged(settings)
    }

    private fun refresh() {
        // Compensation only steers auto-exposure; with manual ISO/shutter it does nothing.
        caps?.let { setChipEnabled(Param.EV, it.exposureCompensation && settings.exposureAuto) }
        refreshChips()
        refreshSlider()
    }

    private fun refreshChips() {
        chips.forEach { (param, chip) ->
            val auto = isAuto(param)
            val isSelected = param == selected
            val value = valueText(param, auto)
            val key = "$isSelected|$auto|$value"
            if (lastChipState[param] != key) {
                lastChipState[param] = key
                chip.text = chipText(param, isSelected, auto, value)
            }
        }
    }

    private fun chipText(param: Param, isSelected: Boolean, auto: Boolean, value: String): CharSequence {
        return SpannableStringBuilder().apply {
            append(param.label, ForegroundColorSpan(if (isSelected) accent else autoColor),
                Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            setSpan(RelativeSizeSpan(0.8f), 0, length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            append("\n")
            val start = length
            append(if (auto) "A $value" else value)
            setSpan(ForegroundColorSpan(if (auto) autoColor else white), start, length,
                Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            if (!auto) setSpan(StyleSpan(Typeface.BOLD), start, length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        }
    }

    private fun valueText(param: Param, auto: Boolean): String {
        val l = live
        val calibrated = caps?.focusCalibrated ?: true
        return when (param) {
            Param.ISO -> (if (auto) l?.iso else settings.iso)?.toString() ?: "–"
            Param.SHUTTER -> (if (auto) l?.exposureNs else settings.exposureNs)
                ?.let(ControlScales::formatShutter) ?: "–"
            Param.WB -> (if (auto) l?.kelvin else settings.wbKelvin)?.let { "${it}K" } ?: "–"
            Param.FOCUS -> (if (auto) l?.focusDiopters else settings.focusDiopters)
                ?.let { ControlScales.formatFocus(it, calibrated) } ?: "–"
            Param.EV -> ControlScales.formatEv(settings.evSteps * (caps?.evStep ?: 0f))
            Param.NR -> ControlScales.formatProcessingMode(settings.noiseReductionMode)
            Param.EDGE -> ControlScales.formatProcessingMode(settings.edgeMode)
        }
    }

    private fun refreshSlider() {
        val param = selected
        val c = caps
        if (param == null || c == null) {
            binding.sliderRow.visibility = View.GONE
            return
        }
        binding.sliderRow.visibility = View.VISIBLE
        val auto = isAuto(param)
        binding.autoButton.isSelected = if (param == Param.EV) settings.evSteps == 0 else auto
        binding.sliderValue.text = valueText(param, auto)

        val slider = binding.valueSlider
        val l = live
        when (param) {
            Param.ISO -> {
                slider.max = isoSteps.lastIndex
                val iso = if (auto) l?.iso else settings.iso
                iso?.let { slider.progress = ControlScales.nearestIndex(isoSteps, it) }
            }
            Param.SHUTTER -> {
                slider.max = shutterSteps.lastIndex
                val ns = if (auto) l?.exposureNs else settings.exposureNs
                ns?.let { slider.progress = ControlScales.nearestIndex(shutterSteps, it) }
            }
            Param.WB -> {
                slider.max = (WhiteBalance.MAX_KELVIN - WhiteBalance.MIN_KELVIN) / ControlScales.KELVIN_STEP
                val k = if (auto) l?.kelvin else settings.wbKelvin
                k?.let {
                    slider.progress = ((it - WhiteBalance.MIN_KELVIN) / ControlScales.KELVIN_STEP.toFloat())
                        .roundToInt()
                }
            }
            Param.FOCUS -> {
                slider.max = ControlScales.FOCUS_STEPS
                val d = if (auto) l?.focusDiopters else settings.focusDiopters
                if (d != null && c.minFocusDiopters > 0f) {
                    slider.progress = ((1f - d / c.minFocusDiopters) * ControlScales.FOCUS_STEPS).roundToInt()
                }
            }
            Param.EV -> {
                val range = c.evRange
                if (range != null) {
                    slider.max = range.upper - range.lower
                    slider.progress = settings.evSteps - range.lower
                }
            }
            Param.NR, Param.EDGE -> binding.sliderRow.visibility = View.GONE
        }
    }
}
