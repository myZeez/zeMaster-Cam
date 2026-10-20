package com.zeez.zecam.hdr

import org.opencv.android.OpenCVLoader

internal object OpenCv {
    private val loaded by lazy { OpenCVLoader.initLocal() }

    fun ensureLoaded() = check(loaded) { "OpenCV gagal dimuat" }
}
