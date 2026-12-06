package com.zeez.zecam.ui

import android.content.Context
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.ViewConfiguration
import android.widget.LinearLayout
import kotlin.math.abs

/**
 * The lens button row, which doubles as a zoom dial: taps go to the buttons, but a horizontal
 * drag past the touch slop is taken over (the button gets a cancel) and reported as a drag.
 */
class ZoomDialRow @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : LinearLayout(context, attrs) {

    interface DragListener {
        fun onDragStart()
        fun onDrag(totalDx: Float)
        fun onDragEnd()
    }

    var dragListener: DragListener? = null
    var dragEnabled = true

    private val touchSlop = ViewConfiguration.get(context).scaledTouchSlop
    private var downX = 0f
    private var dragging = false

    override fun onInterceptTouchEvent(event: MotionEvent): Boolean {
        if (!dragEnabled) return false
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                downX = event.x
                dragging = false
            }
            MotionEvent.ACTION_MOVE -> if (!dragging && abs(event.x - downX) > touchSlop) {
                dragging = true
                parent?.requestDisallowInterceptTouchEvent(true)
                dragListener?.onDragStart()
                return true
            }
        }
        return false
    }

    override fun performClick(): Boolean = super.performClick()

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (!dragging) return super.onTouchEvent(event)
        when (event.actionMasked) {
            MotionEvent.ACTION_MOVE -> dragListener?.onDrag(event.x - downX)
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                dragging = false
                dragListener?.onDragEnd()
            }
        }
        return true
    }
}
