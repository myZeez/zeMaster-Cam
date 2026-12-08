package com.zeez.zecam.gl

import android.graphics.SurfaceTexture
import android.opengl.EGLSurface
import android.opengl.GLES11Ext
import android.opengl.GLES30
import android.os.Handler
import android.os.HandlerThread
import android.os.Process
import android.util.Log
import android.util.Size
import android.view.Surface
import com.zeez.zecam.filter.PhotoFilter
import com.zeez.zecam.filter.PhotoFilterLut
import java.util.concurrent.FutureTask

/**
 * Lightweight zero-copy OpenGL ES 3.0 preview pipeline for Photo mode.
 *
 * Samples Camera2's external OES texture directly and applies the selected [PhotoFilter] via a
 * hardware-interpolated 33x33x33 `GL_TEXTURE_3D` LUT in a single fullscreen pass (< 0.5 ms/frame),
 * enabling instant filter & intensity switching with zero Camera2 session restarts.
 */
class PhotoFilterPipeline(
    private val streamSize: Size,
) {
    private val thread = HandlerThread("PhotoFilterGL", Process.THREAD_PRIORITY_URGENT_DISPLAY).apply { start() }
    private val handler = Handler(thread.looper)

    private lateinit var egl: EglCore
    private lateinit var inputTexture: SurfaceTexture
    private var oesTexture = 0
    private var lutTexture = 0
    private var program = 0
    private var aPosLoc = -1
    private var uTexLoc = -1
    private var uTexMatrixLoc = -1
    private var uLutLoc = -1
    private var uIntensityLoc = -1

    private var previewEgl: EGLSurface? = null
    private var previewSize = Size(1, 1)
    private val stMatrix = FloatArray(16)
    private var hasFrame = false
    private var released = false

    private var activeFilter: PhotoFilter = PhotoFilter.NONE
    private var uploadedFilter: PhotoFilter? = null
    private var activeIntensity: Float = 1f

    /** Camera2 preview target surface. Valid after [start] returns. */
    lateinit var inputSurface: Surface
        private set

    fun start(
        previewSurface: Surface,
        previewBufferSize: Size,
        initialFilter: PhotoFilter,
        initialIntensity: Float,
    ) {
        activeFilter = initialFilter
        activeIntensity = initialIntensity.coerceIn(0f, 1f)
        runOnGlSync {
            egl = EglCore()
            previewSize = previewBufferSize
            previewEgl = egl.createWindowSurface(previewSurface)
            egl.makeCurrent(previewEgl!!)

            program = glProgram(QUAD_VERTEX, PHOTO_LUT_FRAGMENT)
            aPosLoc = GLES30.glGetAttribLocation(program, "aPos")
            uTexLoc = GLES30.glGetUniformLocation(program, "uTex")
            uTexMatrixLoc = GLES30.glGetUniformLocation(program, "uTexMatrix")
            uLutLoc = GLES30.glGetUniformLocation(program, "uLut")
            uIntensityLoc = GLES30.glGetUniformLocation(program, "uIntensity")

            oesTexture = IntArray(1).also { GLES30.glGenTextures(1, it, 0) }[0]
            GLES30.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTexture)
            GLES30.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
            GLES30.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
            GLES30.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
            GLES30.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)

            lutTexture = IntArray(1).also { GLES30.glGenTextures(1, it, 0) }[0]
            GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, lutTexture)
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_WRAP_R, GLES30.GL_CLAMP_TO_EDGE)
            val initLut = PhotoFilterLut.get(initialFilter)
            val n = PhotoFilterLut.SIZE
            GLES30.glTexImage3D(
                GLES30.GL_TEXTURE_3D,
                0,
                GLES30.GL_RGBA8,
                n, n, n,
                0,
                GLES30.GL_RGBA,
                GLES30.GL_UNSIGNED_BYTE,
                initLut.asDirectByteBuffer(),
            )
            uploadedFilter = initialFilter

            inputTexture = SurfaceTexture(oesTexture).apply {
                setDefaultBufferSize(streamSize.width, streamSize.height)
                setOnFrameAvailableListener({ onCameraFrame() }, handler)
            }
            inputSurface = Surface(inputTexture)
        }
    }

    /** Updates the live viewfinder filter & strength immediately without restarting Camera2. */
    fun setFilter(filter: PhotoFilter, intensity: Float) {
        val clamped = intensity.coerceIn(0f, 1f)
        handler.post {
            if (released) return@post
            activeFilter = filter
            activeIntensity = clamped
            if (filter != PhotoFilter.NONE && uploadedFilter != filter && lutTexture != 0) {
                uploadLut(filter)
            }
            if (hasFrame) drawFrame(inputTexture.timestamp)
        }
    }

    fun release() {
        runCatching {
            runOnGlSync {
                released = true
                if (::inputTexture.isInitialized) {
                    inputTexture.setOnFrameAvailableListener(null)
                    inputTexture.release()
                }
                if (::inputSurface.isInitialized) inputSurface.release()
                if (program != 0) {
                    GLES30.glDeleteProgram(program)
                    program = 0
                }
                if (oesTexture != 0) {
                    GLES30.glDeleteTextures(1, intArrayOf(oesTexture), 0)
                    oesTexture = 0
                }
                if (lutTexture != 0) {
                    GLES30.glDeleteTextures(1, intArrayOf(lutTexture), 0)
                    lutTexture = 0
                }
                previewEgl?.let { egl.releaseSurface(it) }
                previewEgl = null
                if (::egl.isInitialized) egl.release()
            }
        }.onFailure { Log.w(TAG, "PhotoFilterPipeline release warning", it) }
        thread.quitSafely()
    }

    private fun onCameraFrame() {
        if (released) return
        try {
            inputTexture.updateTexImage()
            inputTexture.getTransformMatrix(stMatrix)
            hasFrame = true
            drawFrame(inputTexture.timestamp)
        } catch (e: Exception) {
            Log.w(TAG, "PhotoFilterPipeline frame drop: ${e.message}")
        }
    }

    private fun uploadLut(filter: PhotoFilter) {
        val n = PhotoFilterLut.SIZE
        val buf = PhotoFilterLut.get(filter).asDirectByteBuffer()
        GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, lutTexture)
        GLES30.glTexSubImage3D(
            GLES30.GL_TEXTURE_3D,
            0,
            0, 0, 0,
            n, n, n,
            GLES30.GL_RGBA,
            GLES30.GL_UNSIGNED_BYTE,
            buf,
        )
        uploadedFilter = filter
    }

    private fun drawFrame(timestampNs: Long) {
        val surface = previewEgl ?: return
        egl.makeCurrent(surface)
        GLES30.glViewport(0, 0, previewSize.width, previewSize.height)
        GLES30.glUseProgram(program)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTexture)
        GLES30.glUniform1i(uTexLoc, 0)
        GLES30.glUniformMatrix4fv(uTexMatrixLoc, 1, false, stMatrix, 0)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE1)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, lutTexture)
        GLES30.glUniform1i(uLutLoc, 1)

        val effectiveIntensity = if (activeFilter == PhotoFilter.NONE) 0f else activeIntensity
        GLES30.glUniform1f(uIntensityLoc, effectiveIntensity)

        GlQuad.draw(aPosLoc)
        egl.swap(surface, timestampNs)
    }

    private fun runOnGlSync(action: () -> Unit) {
        val task = FutureTask<Unit> {
            action()
            Unit
        }
        handler.post(task)
        task.get()
    }

    private companion object {
        const val TAG = "zeMaster"

        const val PHOTO_LUT_FRAGMENT = """#version 300 es
#extension GL_OES_EGL_image_external_essl3 : require
precision highp float;
in vec2 vTc;
uniform samplerExternalOES uTex;
uniform mat4 uTexMatrix;
uniform highp sampler3D uLut;
uniform float uIntensity;
out vec4 color;
const float LUT_SCALE = 32.0 / 33.0;
const float LUT_OFFSET = 0.5 / 33.0;
void main() {
    vec3 rgb = texture(uTex, (uTexMatrix * vec4(vTc, 0.0, 1.0)).xy).rgb;
    if (uIntensity > 0.001) {
        vec3 graded = texture(uLut, clamp(rgb, 0.0, 1.0) * LUT_SCALE + LUT_OFFSET).rgb;
        rgb = mix(rgb, graded, uIntensity);
    }
    color = vec4(rgb, 1.0);
}"""
    }
}
