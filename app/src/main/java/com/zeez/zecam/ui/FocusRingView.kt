package com.zeez.zecam.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View
import android.view.animation.DecelerateInterpolator
import androidx.core.content.ContextCompat
import com.zeez.zecam.R

/**
 * Minimal pro-camera Tap-to-Focus reticle overlay: animates smoothly on touch with corner ticks
 * and fades away automatically after focus locks.
 */
class FocusRingView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : View(context, attrs) {

    private val density = resources.displayMetrics.density
    private val halfSize = 34f * density
    private val tickLen = 9f * density

    private val ringPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.accent)
        style = Paint.Style.STROKE
        strokeWidth = 1.8f * density
    }
    private val shadowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0x88000000.toInt()
        style = Paint.Style.STROKE
        strokeWidth = 3.2f * density
    }

    private var cx = -1f
    private var cy = -1f
    private var ringScale = 1f
    private var ringAlpha = 0f

    private val fadeOut = Runnable {
        animate().alpha(0f).setDuration(280L).withEndAction {
            ringAlpha = 0f
            invalidate()
        }.start()
    }

    fun showAt(x: Float, y: Float) {
        removeCallbacks(fadeOut)
        animate().cancel()
        cx = x
        cy = y
        ringScale = 1.32f
        ringAlpha = 1f
        alpha = 1f
        scaleX = 1f
        scaleY = 1f
        invalidate()

        val startTime = System.nanoTime()
        val animDurationNs = 180_000_000L
        val interp = DecelerateInterpolator()
        val stepper = object : Runnable {
            override fun run() {
                val t = ((System.nanoTime() - startTime).toFloat() / animDurationNs).coerceIn(0f, 1f)
                ringScale = 1.32f - 0.32f * interp.getInterpolation(t)
                invalidate()
                if (t < 1f) postOnAnimation(this)
            }
        }
        postOnAnimation(stepper)
        postDelayed(fadeOut, 1300L)
    }

    override fun onDraw(canvas: Canvas) {
        if (ringAlpha <= 0f || cx < 0f || cy < 0f) return
        val r = halfSize * ringScale
        val l = cx - r
        val t = cy - r
        val ri = cx + r
        val b = cy + r

        drawReticle(canvas, l, t, ri, b, shadowPaint)
        drawReticle(canvas, l, t, ri, b, ringPaint)
    }

    private fun drawReticle(canvas: Canvas, l: Float, t: Float, r: Float, b: Float, p: Paint) {
        canvas.drawRect(l, t, r, b, p)
        val midX = (l + r) * 0.5f
        val midY = (t + b) * 0.5f
        // Subtle inward midpoint ticks like cinema monitors
        canvas.drawLine(midX, t, midX, t + tickLen * 0.65f, p)
        canvas.drawLine(midX, b, midX, b - tickLen * 0.65f, p)
        canvas.drawLine(l, midY, l + tickLen * 0.65f, midY, p)
        canvas.drawLine(r, midY, r - tickLen * 0.65f, midY, p)
    }
}
