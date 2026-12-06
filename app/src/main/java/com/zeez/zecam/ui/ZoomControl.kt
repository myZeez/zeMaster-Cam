package com.zeez.zecam.ui

import android.animation.ValueAnimator
import android.annotation.SuppressLint
import android.graphics.Typeface
import android.util.Range
import android.view.Choreographer
import android.view.Gravity
import android.view.HapticFeedbackConstants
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
 * iPhone/OPPO-style zoom: lens preset buttons where the active one shows the live zoom value,
 * pinch on the viewfinder, drag along the button row like a dial, eased log-scale animation
 * between presets, and a haptic tick whenever zoom passes a preset.
 *
 * In zoom mode presets just move the zoom ratio (the HAL swaps lenses seamlessly). Buttons that
 * need a different camera (front/back, or any lens in RAW lens mode) go to [onLensTap] instead.
 */
@SuppressLint("ClickableViewAccessibility")
class ZoomControl(
    private val row: ZoomDialRow,
    private val indicator: TextView,
    viewfinder: View,
    private val lenses: List<Lens>,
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
) {
    private val context = row.context
    private var range: Range<Float>? = null
    private var presets: List<Pair<Lens, Float>> = emptyList()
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

    init {
        viewfinder.setOnTouchListener { _, event -> scaleDetector.onTouchEvent(event); true }

        row.dragListener = object : ZoomDialRow.DragListener {
            private var startZoom = 1f

            override fun onDragStart() {
                animator?.cancel()
                startZoom = zoom
            }

            // Dragging left zooms in, like turning a dial; one doubling per DIAL_DP_PER_DOUBLING.
            override fun onDrag(totalDx: Float) {
                val px = DIAL_DP_PER_DOUBLING * context.resources.displayMetrics.density
                setZoom(startZoom * exp(-totalDx / px * LN2), fromUser = true)
            }

            override fun onDragEnd() = onZoomSettled(zoom)
        }
        buildButtons()
    }

    /**
     * Called after each camera (re)start. [zoomRange] null means fixed framing (lens mode):
     * buttons then pick lenses. [presetFor] maps a back lens to its zoom ratio on this camera.
     */
    fun configure(lens: Lens, zoomRange: Range<Float>?, currentZoom: Float?, presetFor: (Lens) -> Float) {
        animator?.cancel()
        currentLens = lens
        range = zoomRange
        zoom = currentZoom ?: 1f
        presets = if (zoomRange != null && !lens.front) {
            lenses.filter { !it.front && it.cameraId == lens.cameraId }
                .map { it to presetFor(it) }
                // e.g. UW at 60 fps, where the usable range starts at 1x: that button switches nothing.
                .filter { it.second >= zoomRange.lower * PRESET_TOLERANCE && it.second <= zoomRange.upper }
                .sortedBy { it.second }
        } else {
            emptyList()
        }
        row.dragEnabled = zoomRange != null
        refreshButtons()
    }

    /** Lens a zoom value frames like (the widest preset not wider than [ratio]). */
    fun lensFor(ratio: Float): Lens =
        presets.lastOrNull { ratio >= it.second * PRESET_TOLERANCE }?.first ?: presets.firstOrNull()?.first ?: currentLens

    private fun buildButtons() {
        val gap = (6 * context.resources.displayMetrics.density).toInt()
        row.removeAllViews()
        // Front camera has its own dedicated flip button beside the shutter.
        lenses.filter { !it.front }.forEach { lens ->
            val button = TextView(context).apply {
                text = lens.label
                setBackgroundResource(R.drawable.auto_button_bg)
                setTextColor(ContextCompat.getColorStateList(context, R.color.auto_button_text))
                textSize = 12f
                setTypeface(typeface, Typeface.BOLD)
                gravity = Gravity.CENTER
                minWidth = (48 * context.resources.displayMetrics.density).toInt()
                setPadding(gap * 2, gap, gap * 2, gap)
                tag = lens
                setOnClickListener { onButton(lens) }
            }
            val params = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply {
                marginStart = gap
                marginEnd = gap
            }
            row.addView(button, params)
        }
    }

    private fun onButton(lens: Lens) {
        val target = presets.firstOrNull { it.first == lens }?.second
        if (target == null) {
            // Different camera (front <-> back) or lens mode: the activity rebuilds the camera.
            if (lens != currentLens) onLensTap(lens)
            return
        }
        animateTo(target)
    }

    private fun animateTo(target: Float) {
        animator?.cancel()
        // e.g. 0.6x -> 5x stops at 1x, so the last stretch starts from the main lens.
        val stop = waypoint(zoom, target)
        chainTarget = if (stop != null) target else null
        val from = ln(zoom)
        val to = ln(stop ?: target)
        if (abs(to - from) < 1e-3) return
        val token = ++animationToken
        prepareZoom(zoom, stop ?: target) { minDuration -> if (token == animationToken) startAnimation(from, to, minDuration) }
    }

    private fun startAnimation(from: Float, to: Float, minDurationMs: Long) {
        // Longer for bigger jumps: the camera only shows 30 frames a second, and a short or
        // front-loaded animation packs most of the zoom into 2-3 frames (measured: +72% in one
        // frame on 1x -> 5x), which reads as a jolt. ~0.2 stops per frame at the fastest point.
        val stops = abs(to - from) / LN2
        animator = ValueAnimator.ofFloat(0f, 1f).apply {
            duration = maxOf((ANIMATION_BASE_MS + ANIMATION_MS_PER_STOP * stops).toLong().coerceAtMost(ANIMATION_MAX_MS), minDurationMs)
            // Gentle sine-like ease-in-out S-curve: smooth start, steady glide (no midpoint jolt), smooth stop.
            interpolator = PathInterpolator(0.35f, 0f, 0.65f, 1f)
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
        if (presets.any { crossed(previous, zoom, it.second) }) {
            row.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        }
        if (fromUser) {
            // Coalesce high-frequency touch events to at most one capture-request update per display frame.
            if (pendingZoom == null) Choreographer.getInstance().postFrameCallback(frameCallback)
            pendingZoom = zoom
        } else {
            // ValueAnimator is already vsync-aligned; apply immediately without an extra frame delay.
            pendingZoom = null
            onZoom(zoom)
        }
        showIndicator()
        refreshButtons()
    }

    private fun crossed(a: Float, b: Float, mark: Float) = (a < mark && b >= mark) || (a > mark && b <= mark)

    private fun showIndicator() {
        indicator.text = format(zoom)
        indicator.animate().cancel()
        indicator.alpha = 1f
        indicator.removeCallbacks(hideIndicator)
        indicator.postDelayed(hideIndicator, INDICATOR_HOLD_MS)
    }

    private fun refreshButtons() {
        if (currentLens.front) {
            row.visibility = View.GONE
            return
        }
        val active = if (presets.isEmpty()) currentLens else lensFor(zoom)
        val presetLenses = presets.map { it.first }.toSet()
        // For a standalone auxiliary camera (e.g. UW ID "2" whose own zoom range starts at 1.0),
        // scale the displayed label by its optical factor so 1.0x on UW reads as 0.7x, not 1x.
        val displayScale = if (currentLens.physicalId == null && currentLens.zoomFactor < 0.95f && (range?.lower ?: 1f) >= 0.99f) {
            currentLens.zoomFactor
        } else {
            1f
        }
        var visibleCount = 0
        for (i in 0 until row.childCount) {
            val button = row.getChildAt(i) as TextView
            val lens = button.tag as Lens
            // Separate back camera IDs (e.g. UW ID "2" on Redmi Note 14 Pro 5G) stay visible so
            // tapping them switches cameras; logical-camera lenses filter to the active zoom range.
            val separateCamera = !lens.front && lens.cameraId != currentLens.cameraId
            val visible = presets.isEmpty() || separateCamera || lens in presetLenses
            button.visibility = if (visible) View.VISIBLE else View.GONE
            if (!visible) continue
            visibleCount++
            val selected = lens == active
            button.isSelected = selected
            // The active preset button shows the live zoom, the rest their own label.
            button.text = if (selected && presets.isNotEmpty()) format(zoom * displayScale) else lens.label
        }
        row.visibility = if (visibleCount > 0) View.VISIBLE else View.GONE
    }

    private fun format(value: Float): String = when {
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
        const val ANIMATION_BASE_MS = 260f
        const val ANIMATION_MS_PER_STOP = 190f
        const val ANIMATION_MAX_MS = 900L
        const val INDICATOR_HOLD_MS = 900L
        const val INDICATOR_FADE_MS = 250L
        const val DIAL_DP_PER_DOUBLING = 110f
        const val PRESET_TOLERANCE = 0.97f
        val LN2 = ln(2f)
    }
}
