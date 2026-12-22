package com.zeez.zecam.ui

import android.animation.ValueAnimator
import android.annotation.SuppressLint
import android.graphics.Typeface
import android.util.Range
import android.view.Choreographer
import android.view.GestureDetector
import android.view.Gravity
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.View
import android.view.ViewGroup
import android.view.animation.PathInterpolator
import android.widget.LinearLayout
import android.widget.TextView
import androidx.core.content.ContextCompat
import com.zeez.zecam.R
import com.zeez.zecam.camera.Lens
import java.util.Locale
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.roundToInt

/**
 * Pro-camera zoom & focal-length selector:
 *  - In Photo mode: classic 35mm-equivalent focal-length presets (`15mm`, `23mm`, `35mm`, `50mm`,
 *    `70mm`, `115mm`) filtered to what the camera's zoom range & lenses support, giving a true
 *    interchangeable-lens feel while snapping physical UW / Main / Tele stops to exact optical ratios.
 *  - In Video mode: optical lens stops (`0.6×`, `1×`, `5×`) for seamless dual-lens pairing.
 *  - Supports pinch-to-zoom on viewfinder, horizontal dial dragging on the row, eased log-scale
 *    animations, and haptic ticks on every preset crossing.
 */
@SuppressLint("ClickableViewAccessibility")
class ZoomControl(
    private val row: ZoomDialRow,
    private val indicator: TextView,
    viewfinder: View,
    lenses: List<Lens>,
    private val onZoom: (Float) -> Unit,
    private val onZoomSettled: (Float) -> Unit,
    private val onLensTap: (Lens) -> Unit,
    /**
     * Runs before a preset animation from one zoom to another; calls start when the camera is
     * ready, with the shortest duration (ms) the animation may take.
     */
    private val prepareZoom: (from: Float, to: Float, start: (minDurationMs: Long) -> Unit) -> Unit = { _, _, start -> start(0L) },
    /** The user took over zooming (pinch or dial), interrupting any preset animation. */
    private val onUserZoom: () -> Unit = {},
    /** A zoom a preset animation from one zoom to another should stop at on the way, if any. */
    private val waypoint: (from: Float, to: Float) -> Float? = { _, _ -> null },
    /** Single-tap on the viewfinder (non-pinch) for Tap-to-Focus + metering. */
    private val onTap: ((x: Float, y: Float, viewW: Int, viewH: Int) -> Unit)? = null,
) {
    private data class FocalStop(
        val label: String,
        val focalMm: Int,
        /** Non-null when this stop is reachable via zoom ratio on the currently open camera. */
        val zoomRatio: Float?,
        /** Physical lens behind this stop (non-null for camera switches or RAW lens mode). */
        val lens: Lens?,
    )

    private val context = row.context
    private val density = context.resources.displayMetrics.density
    private var lenses: List<Lens> = lenses
    private var range: Range<Float>? = null
    private var presets: List<Pair<Lens, Float>> = emptyList()
    private var stops: List<FocalStop> = emptyList()
    private var focalDisplayMode = false
    private var mainFocalMm = lenses.firstOrNull { it.key == "main" }?.equivalentFocalMm
        ?.takeIf { it > 0 } ?: DEFAULT_MAIN_FOCAL_MM
    private var currentLens: Lens = lenses.first()
    private var zoom = 1f
    private var animator: ValueAnimator? = null
    // Bumped by every new animation or user gesture, so a late prepareZoom callback is dropped.
    private var animationToken = 0
    // Final target while an animation runs to a waypoint first.
    private var chainTarget: Float? = null

    private var pendingZoom: Float? = null
    private val frameCallback = Choreographer.FrameCallback {
        pendingZoom?.let(onZoom)
        pendingZoom = null
    }
    private val hideIndicator = Runnable { indicator.animate().alpha(0f).setDuration(INDICATOR_FADE_MS).start() }

    private val scaleDetector = ScaleGestureDetector(
        context,
        object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScaleBegin(detector: ScaleGestureDetector) = range != null

            override fun onScale(detector: ScaleGestureDetector): Boolean {
                setZoom(zoom * detector.scaleFactor, fromUser = true)
                return true
            }

            override fun onScaleEnd(detector: ScaleGestureDetector) = onZoomSettled(zoom)
        },
    )

    private val tapDetector = GestureDetector(
        context,
        object : GestureDetector.SimpleOnGestureListener() {
            override fun onSingleTapUp(e: MotionEvent): Boolean {
                if (!scaleDetector.isInProgress && viewfinder.width > 0 && viewfinder.height > 0) {
                    onTap?.invoke(e.x, e.y, viewfinder.width, viewfinder.height)
                    return true
                }
                return false
            }
        },
    )

    init {
        viewfinder.setOnTouchListener { _, event ->
            scaleDetector.onTouchEvent(event)
            if (event.pointerCount <= 1) tapDetector.onTouchEvent(event)
            true
        }

        row.dragListener = object : ZoomDialRow.DragListener {
            private var startZoom = 1f

            override fun onDragStart() {
                animator?.cancel()
                startZoom = zoom
            }

            // Dragging left zooms in, like turning a dial; one doubling per DIAL_DP_PER_DOUBLING.
            override fun onDrag(totalDx: Float) {
                val px = DIAL_DP_PER_DOUBLING * density
                setZoom(startZoom * exp(-totalDx / px * LN2), fromUser = true)
            }

            override fun onDragEnd() = onZoomSettled(zoom)
        }
    }

    /** Refreshes discovered hardware lenses after runtime camera permission is granted on first install. */
    fun updateLenses(newLenses: List<Lens>) {
        if (newLenses.isEmpty()) return
        lenses = newLenses
        mainFocalMm = newLenses.firstOrNull { it.key == "main" }?.equivalentFocalMm
            ?.takeIf { it > 0 } ?: DEFAULT_MAIN_FOCAL_MM
        currentLens = newLenses.firstOrNull { it.key == currentLens.key }
            ?: newLenses.firstOrNull { it.key == "main" }
            ?: newLenses.first()
    }

    /**
     * Called after each camera (re)start. [zoomRange] null means fixed framing (RAW lens mode):
     * buttons then pick physical lenses. When [showFocalLengths] is true (Photo mode), displays
     * classic camera focal lengths (15mm, 23mm, 35mm, 50mm, 70mm, 115mm).
     */
    fun configure(
        lens: Lens,
        zoomRange: Range<Float>?,
        currentZoom: Float?,
        showFocalLengths: Boolean = false,
        presetFor: (Lens) -> Float,
    ) {
        animator?.cancel()
        currentLens = lens
        range = zoomRange
        zoom = currentZoom ?: 1f
        focalDisplayMode = showFocalLengths && !lens.front
        presets = if (zoomRange != null && !lens.front) {
            lenses.filter { !it.front && it.cameraId == lens.cameraId }
                .map { it to presetFor(it) }
                .filter { it.second >= zoomRange.lower * PRESET_TOLERANCE && it.second <= zoomRange.upper }
                .sortedBy { it.second }
        } else {
            emptyList()
        }
        row.dragEnabled = zoomRange != null
        rebuildStops(zoomRange, presetFor)
        refreshButtons()
    }

    /** Lens a zoom value frames like (the widest optical preset not wider than [ratio]). */
    fun lensFor(ratio: Float): Lens =
        presets.lastOrNull { ratio >= it.second * PRESET_TOLERANCE }?.first ?: presets.firstOrNull()?.first ?: currentLens

    private fun rebuildStops(zoomRange: Range<Float>?, presetFor: (Lens) -> Float) {
        row.removeAllViews()
        if (currentLens.front) {
            stops = emptyList()
            row.visibility = View.GONE
            return
        }

        val backLenses = lenses.filter { !it.front }
        val lockedSingleZoom = zoomRange != null && zoomRange.lower == zoomRange.upper

        stops = if (focalDisplayMode) {
            buildFocalStops(backLenses, zoomRange, lockedSingleZoom, presetFor)
        } else {
            buildLensStops(backLenses, zoomRange, lockedSingleZoom)
        }

        val compact = stops.size >= 5
        val padH = ((if (compact) 7 else 11) * density).roundToInt()
        val padV = (6 * density).roundToInt()
        val marginH = ((if (compact) 3 else 6) * density).roundToInt()
        val minW = ((if (compact) 42 else 48) * density).roundToInt()
        val fontSizeSp = if (compact) 11f else 12f

        stops.forEach { stop ->
            val button = TextView(context).apply {
                text = stop.label
                setBackgroundResource(R.drawable.auto_button_bg)
                setTextColor(ContextCompat.getColorStateList(context, R.color.auto_button_text))
                textSize = fontSizeSp
                setTypeface(typeface, Typeface.BOLD)
                gravity = Gravity.CENTER
                minWidth = minW
                maxLines = 1
                setPadding(padH, padV, padH, padV)
                tag = stop
                setOnClickListener { onStopTapped(stop) }
            }
            val params = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply {
                marginStart = marginH
                marginEnd = marginH
            }
            row.addView(button, params)
        }
    }

    private fun buildFocalStops(
        backLenses: List<Lens>,
        zoomRange: Range<Float>?,
        lockedSingleZoom: Boolean,
        presetFor: (Lens) -> Float,
    ): List<FocalStop> {
        // RAW lens mode (no continuous zoom): show physical back lenses with their mm focal labels.
        if (zoomRange == null) {
            return backLenses.map { lens ->
                val mm = lens.equivalentFocalMm.takeIf { it > 0 } ?: mainFocalMm
                FocalStop(label = "${mm}mm", focalMm = mm, zoomRatio = null, lens = lens)
            }
        }

        val result = ArrayList<FocalStop>()
        val isStandaloneAux = currentLens.physicalId == null && currentLens.zoomFactor < 0.95f && zoomRange.lower >= 0.99f
        val mainLens = backLenses.firstOrNull { it.key == "main" }

        // Separate physical ultra-wide camera (e.g. Redmi Note 14 Pro 5G ID "2"): include as switchable stop.
        if (!lockedSingleZoom) {
            backLenses.filter { it.cameraId != currentLens.cameraId }.forEach { other ->
                val mm = other.equivalentFocalMm.takeIf { it > 0 } ?: (mainFocalMm * other.zoomFactor).roundToInt()
                result += FocalStop(label = "${mm}mm", focalMm = mm, zoomRatio = null, lens = other)
            }
        }

        if (isStandaloneAux) {
            val auxMm = currentLens.equivalentFocalMm.takeIf { it > 0 } ?: 15
            result += FocalStop(label = "${auxMm}mm", focalMm = auxMm, zoomRatio = 1f, lens = currentLens)
            // Also offer main lens switch if not already added above
            if (mainLens != null && result.none { it.lens == mainLens }) {
                result += FocalStop(label = "${mainFocalMm}mm", focalMm = mainFocalMm, zoomRatio = null, lens = mainLens)
            }
            return result.sortedBy { it.focalMm }
        }

        // Standard logical back camera with full continuous zoom: classic camera focal lengths.
        val opticalStops = presets // (Lens, exact optical zoom ratio)
        val candidates = CLASSIC_FOCAL_MMS.toMutableList()
        // Always ensure the phone's exact main focal length is represented cleanly (e.g. 23mm or 24mm).
        if (candidates.none { abs(it - mainFocalMm) <= 2 }) {
            candidates += mainFocalMm
        }
        // Include optical UW & Tele focal lengths if distinct from classic list
        opticalStops.forEach { (lens, _) ->
            val mm = lens.equivalentFocalMm
            if (mm > 0 && candidates.none { abs(it - mm) <= 2 }) {
                candidates += mm
            }
        }

        candidates.distinct().sorted().forEach { mm ->
            // Snap to an optical lens's exact calibrated ratio when within +-12% of its focal length.
            val matchingOptical = opticalStops.minByOrNull { (lens, _) ->
                abs(lens.equivalentFocalMm - mm)
            }?.takeIf { (lens, _) ->
                lens.equivalentFocalMm > 0 && abs(lens.equivalentFocalMm - mm) <= maxOf(2, (mm * 0.12f).roundToInt())
            }
            val ratio = matchingOptical?.second ?: (mm.toFloat() / mainFocalMm.toFloat())
            val snappedRatio = when {
                ratio >= zoomRange.lower && ratio <= zoomRange.upper -> ratio
                ratio >= zoomRange.lower * PRESET_TOLERANCE && ratio <= zoomRange.upper -> zoomRange.lower
                else -> null
            }
            if (snappedRatio != null) {
                // Avoid duplicate ratios if two candidates collapse onto the same stop.
                if (result.none { it.zoomRatio != null && abs(it.zoomRatio - snappedRatio) < 0.08f }) {
                    val displayMm = matchingOptical?.first?.equivalentFocalMm?.takeIf { it > 0 } ?: mm
                    result += FocalStop(
                        label = "${displayMm}mm",
                        focalMm = displayMm,
                        zoomRatio = snappedRatio,
                        lens = matchingOptical?.first,
                    )
                }
            }
        }
        return result.sortedBy { it.focalMm }
    }

    private fun buildLensStops(
        backLenses: List<Lens>,
        zoomRange: Range<Float>?,
        lockedSingleZoom: Boolean,
    ): List<FocalStop> {
        val presetMap = presets.toMap()
        val result = backLenses.mapNotNull { lens ->
            val separateCamera = !lockedSingleZoom && lens.cameraId != currentLens.cameraId
            val inRange = presets.isEmpty() || separateCamera || lens in presetMap
            if (!inRange) return@mapNotNull null
            FocalStop(
                label = lens.label,
                focalMm = lens.equivalentFocalMm,
                zoomRatio = presetMap[lens],
                lens = lens,
            )
        }.toMutableList()

        // Always offer a crisp 2x video zoom preset when continuous zoom on the main/logical camera
        // reaches >= 2.0x and no dedicated ~2x optical lens stop is already present.
        val isStandaloneUw = currentLens.physicalId == null && currentLens.zoomFactor < 0.95f &&
            (zoomRange?.lower ?: 1f) >= 0.99f
        if (zoomRange != null && !lockedSingleZoom && !isStandaloneUw && zoomRange.upper >= 2.0f) {
            val has2x = result.any { stop ->
                val z = stop.zoomRatio ?: stop.lens?.zoomFactor ?: 0f
                z in 1.75f..2.35f
            }
            if (!has2x) {
                result += FocalStop(
                    label = "2×",
                    focalMm = (mainFocalMm * 2f).roundToInt(),
                    zoomRatio = 2f,
                    lens = null,
                )
            }
        }
        return result.sortedBy { it.zoomRatio ?: it.lens?.zoomFactor ?: 1f }
    }

    private fun onStopTapped(stop: FocalStop) {
        val target = stop.zoomRatio
        if (target == null) {
            val targetLens = stop.lens ?: return
            if (targetLens != currentLens) onLensTap(targetLens)
            return
        }
        animateTo(target)
    }

    private fun animateTo(target: Float) {
        animator?.cancel()
        val stop = waypoint(zoom, target)
        chainTarget = if (stop != null) target else null
        val from = ln(zoom)
        val to = ln(stop ?: target)
        if (abs(to - from) < 1e-3) return
        val token = ++animationToken
        prepareZoom(zoom, stop ?: target) { minDuration -> if (token == animationToken) startAnimation(from, to, minDuration) }
    }

    private fun startAnimation(from: Float, to: Float, minDurationMs: Long) {
        val stopsDiff = abs(to - from) / LN2
        val photoFast = focalDisplayMode
        val rawMs = if (photoFast) {
            (PHOTO_ANIMATION_BASE_MS + PHOTO_ANIMATION_MS_PER_STOP * stopsDiff).toLong()
                .coerceAtMost(PHOTO_ANIMATION_MAX_MS)
        } else {
            (ANIMATION_BASE_MS + ANIMATION_MS_PER_STOP * stopsDiff).toLong()
                .coerceAtMost(ANIMATION_MAX_MS)
        }
        animator = ValueAnimator.ofFloat(0f, 1f).apply {
            duration = maxOf(rawMs, minDurationMs)
            // Photo mode uses a crisp, fast ease-out; Video mode keeps its cinematic S-curve glide.
            interpolator = if (photoFast) {
                PathInterpolator(0.22f, 1f, 0.36f, 1f)
            } else {
                PathInterpolator(0.65f, 0f, 0.35f, 1f)
            }
            addUpdateListener { setZoom(exp(from + (to - from) * it.animatedFraction), fromUser = false) }
            doOnEnd {
                onZoomSettled(zoom)
                chainTarget?.let {
                    chainTarget = null
                    animateTo(it)
                }
            }
            start()
        }
    }

    private fun setZoom(value: Float, fromUser: Boolean) {
        val r = range ?: return
        if (fromUser) {
            animator?.cancel()
            animationToken++
            chainTarget = null
            onUserZoom()
        }
        val previous = zoom
        val clamped = value.coerceIn(r.lower, r.upper)
        if (clamped == previous) return
        zoom = clamped
        if (fromUser) {
            if (pendingZoom == null) Choreographer.getInstance().postFrameCallback(frameCallback)
            pendingZoom = zoom
        } else {
            pendingZoom = null
            onZoom(zoom)
        }
        showIndicator()
        refreshButtons()
    }

    private fun displayScale(): Float =
        if (currentLens.physicalId == null && currentLens.zoomFactor < 0.95f && (range?.lower ?: 1f) >= 0.99f) {
            currentLens.zoomFactor
        } else {
            1f
        }

    private fun liveFocalMm(ratio: Float): Int =
        (mainFocalMm * ratio * displayScale()).roundToInt().coerceAtLeast(1)

    private fun showIndicator() {
        indicator.text = if (focalDisplayMode) {
            "${liveFocalMm(zoom)}mm"
        } else {
            formatZoom(zoom * displayScale())
        }
        indicator.animate().cancel()
        indicator.alpha = 1f
        indicator.removeCallbacks(hideIndicator)
        indicator.postDelayed(hideIndicator, INDICATOR_HOLD_MS)
    }

    private fun refreshButtons() {
        if (currentLens.front || stops.isEmpty()) {
            row.visibility = View.GONE
            return
        }
        val activeStop = findActiveStop()
        val scale = displayScale()
        val liveMm = liveFocalMm(zoom)

        for (i in 0 until row.childCount) {
            val button = row.getChildAt(i) as TextView
            val stop = button.tag as FocalStop
            val selected = stop == activeStop
            button.isSelected = selected
            button.text = when {
                !selected || range == null -> stop.label
                focalDisplayMode -> {
                    // Show the stop's clean focal label when close to it, or live mm while pinching/dragging.
                    val nearStop = stop.zoomRatio != null && abs(ln(zoom / stop.zoomRatio)) < 0.04f
                    if (nearStop) stop.label else "${liveMm}mm"
                }
                else -> formatZoom(zoom * scale)
            }
        }
        row.visibility = View.VISIBLE
    }

    private fun findActiveStop(): FocalStop? {
        if (range == null) {
            return stops.firstOrNull { it.lens == currentLens } ?: stops.firstOrNull()
        }
        if (focalDisplayMode) {
            // Pick the stop whose zoom ratio is closest in log-space (so 35mm vs 50mm feels balanced).
            val zoomable = stops.filter { it.zoomRatio != null }
            return zoomable.minByOrNull { abs(ln(zoom / it.zoomRatio!!)) }
                ?: stops.firstOrNull { it.lens == currentLens }
        }
        val zoomable = stops.filter { it.zoomRatio != null }.sortedBy { it.zoomRatio }
        if (zoomable.isNotEmpty()) {
            return zoomable.lastOrNull { zoom >= it.zoomRatio!! * PRESET_TOLERANCE } ?: zoomable.first()
        }
        val activeLens = lensFor(zoom)
        return stops.firstOrNull { it.lens == activeLens } ?: stops.firstOrNull()
    }

    private fun formatZoom(value: Float): String = when {
        abs(value - value.roundToInt()) < 0.05f -> "${value.roundToInt()}×"
        else -> String.format(Locale.US, "%.1f×", value)
    }

    private inline fun ValueAnimator.doOnEnd(crossinline action: () -> Unit) {
        addListener(object : android.animation.AnimatorListenerAdapter() {
            private var cancelled = false
            override fun onAnimationCancel(animation: android.animation.Animator) {
                cancelled = true
            }

            override fun onAnimationEnd(animation: android.animation.Animator) {
                if (!cancelled) action()
            }
        })
    }

    private companion object {
        val CLASSIC_FOCAL_MMS = listOf(15, 23, 35, 50, 70, 115)
        const val DEFAULT_MAIN_FOCAL_MM = 23
        const val ANIMATION_BASE_MS = 480f
        const val ANIMATION_MS_PER_STOP = 280f
        const val ANIMATION_MAX_MS = 1150L
        const val PHOTO_ANIMATION_BASE_MS = 165f
        const val PHOTO_ANIMATION_MS_PER_STOP = 70f
        const val PHOTO_ANIMATION_MAX_MS = 300L
        const val INDICATOR_HOLD_MS = 900L
        const val INDICATOR_FADE_MS = 250L
        const val DIAL_DP_PER_DOUBLING = 110f
        const val PRESET_TOLERANCE = 0.97f
        val LN2 = ln(2f)
    }
}
