package com.zeez.zecam.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View
import com.zeez.zecam.R

/**
 * Crisp photography composition grid overlaid on the viewfinder (Rule of Thirds 3x3,
 * 4x4 grid, Golden Ratio / Phi 38.2%-61.8%, or Off).
 */
class GridOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : View(context, attrs) {

    enum class Mode(val labelRes: Int) {
        OFF(R.string.grid_off),
        RULE_OF_THIRDS(R.string.grid_3x3),
        GRID_4X4(R.string.grid_4x4),
        GOLDEN_RATIO(R.string.grid_golden),
    }

    var mode: Mode = Mode.OFF
        set(value) {
            if (field == value) return
            field = value
            visibility = if (value == Mode.OFF) GONE else VISIBLE
            invalidate()
        }

    private val density = resources.displayMetrics.density

    private val shadowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(72, 0, 0, 0)
        strokeWidth = 2.2f * density
        style = Paint.Style.STROKE
    }

    private val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(155, 255, 255, 255)
        strokeWidth = 1.0f * density
        style = Paint.Style.STROKE
    }

    init {
        visibility = GONE
        isClickable = false
        isFocusable = false
    }

    override fun onDraw(canvas: Canvas) {
        val fractions = when (mode) {
            Mode.OFF -> return
            Mode.RULE_OF_THIRDS -> THIRDS
            Mode.GRID_4X4 -> FOURTHS
            Mode.GOLDEN_RATIO -> GOLDEN
        }
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0f || h <= 0f) return

        drawLines(canvas, w, h, fractions, shadowPaint)
        drawLines(canvas, w, h, fractions, linePaint)
    }

    private fun drawLines(canvas: Canvas, w: Float, h: Float, fractions: FloatArray, paint: Paint) {
        for (f in fractions) {
            val x = w * f
            val y = h * f
            canvas.drawLine(x, 0f, x, h, paint)
            canvas.drawLine(0f, y, w, y, paint)
        }
    }

    private companion object {
        val THIRDS = floatArrayOf(1f / 3f, 2f / 3f)
        val FOURTHS = floatArrayOf(0.25f, 0.50f, 0.75f)
        // Exact Phi / Golden Ratio grid: 1 / (1 + phi) and phi / (1 + phi).
        val GOLDEN = floatArrayOf(0.381966f, 0.618034f)
    }
}
