package com.zeez.zecam.gl

import android.view.Surface

/** A GPU path between the camera and the preview/encoder. */
interface FramePipeline {
    /** The zoom the picture should show. */
    fun setDisplayZoom(zoom: Float)

    /** Starts feeding the encoder; call after the recorder has started. */
    fun startEncoding(encoder: Surface)

    /** Stops feeding the encoder; call before stopping the recorder. */
    fun stopEncoding()

    fun release()
}
