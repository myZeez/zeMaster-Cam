package com.zeez.zecam.gl

import android.graphics.SurfaceTexture
import android.opengl.GLES11Ext
import android.opengl.GLES30
import android.os.Handler
import android.util.Size
import android.view.Surface
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** An RGBA texture with its own framebuffer. */
internal class GlTarget {
    var texture = 0
        private set
    var framebuffer = 0
        private set
    var size = Size(1, 1)
        private set

    fun allocate(size: Size) {
        this.size = size
        texture = IntArray(1).also { GLES30.glGenTextures(1, it, 0) }[0]
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texture)
        GLES30.glTexStorage2D(GLES30.GL_TEXTURE_2D, 1, GLES30.GL_RGBA8, size.width, size.height)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        framebuffer = IntArray(1).also { GLES30.glGenFramebuffers(1, it, 0) }[0]
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, framebuffer)
        GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0, GLES30.GL_TEXTURE_2D, texture, 0)
        check(GLES30.glCheckFramebufferStatus(GLES30.GL_FRAMEBUFFER) == GLES30.GL_FRAMEBUFFER_COMPLETE) { "Framebuffer incomplete" }
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
    }

    fun bind() = GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, framebuffer)

    fun copyTo(other: GlTarget, size: Size) {
        GLES30.glBindFramebuffer(GLES30.GL_READ_FRAMEBUFFER, framebuffer)
        GLES30.glBindFramebuffer(GLES30.GL_DRAW_FRAMEBUFFER, other.framebuffer)
        GLES30.glBlitFramebuffer(
            0, 0, size.width, size.height, 0, 0, size.width, size.height,
            GLES30.GL_COLOR_BUFFER_BIT, GLES30.GL_NEAREST,
        )
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
    }

    fun release() {
        if (framebuffer != 0) GLES30.glDeleteFramebuffers(1, intArrayOf(framebuffer), 0)
        if (texture != 0) GLES30.glDeleteTextures(1, intArrayOf(texture), 0)
        framebuffer = 0
        texture = 0
    }
}

/** Compiled OES-copy shader with cached uniform/attribute locations (no per-frame driver queries). */
internal class OesCopyProgram {
    val program = glProgram(QUAD_VERTEX, OES_COPY_FRAGMENT)
    val aPos = GLES30.glGetAttribLocation(program, "aPos")
    val uTex = GLES30.glGetUniformLocation(program, "uTex")
    val uTexMatrix = GLES30.glGetUniformLocation(program, "uTexMatrix")

    fun draw(oesTexture: Int, stMatrix: FloatArray) {
        GLES30.glUseProgram(program)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTexture)
        GLES30.glUniform1i(uTex, 0)
        GLES30.glUniformMatrix4fv(uTexMatrix, 1, false, stMatrix, 0)
        GlQuad.draw(aPos)
    }

    fun release() {
        if (program != 0) GLES30.glDeleteProgram(program)
    }
}

/** Ultra-fast 1-tap 2D texture blit with 3x3 UV orientation matrix (~0.12ms for encoder rotation). */
internal class Passthrough2dProgram {
    val program = glProgram(QUAD_VERTEX, PASSTHROUGH_2D_FRAGMENT)
    val aPos = GLES30.glGetAttribLocation(program, "aPos")
    val uTex = GLES30.glGetUniformLocation(program, "uTex")
    val uOut = GLES30.glGetUniformLocation(program, "uOut")

    fun draw(tex2d: Int, outMat3: FloatArray) {
        GLES30.glUseProgram(program)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, tex2d)
        GLES30.glUniform1i(uTex, 0)
        GLES30.glUniformMatrix3fv(uOut, 1, false, outMat3, 0)
        GlQuad.draw(aPos)
    }

    fun release() {
        if (program != 0) GLES30.glDeleteProgram(program)
    }
}

/**
 * One camera stream into the GPU: an external texture fed by the camera, copied upright into
 * [upright] on every frame ([update]).
 */
internal class CameraInput(private val streamSize: Size, sensorOrientation: Int) {
    val uprightSize: Size = if (sensorOrientation % 180 == 0) streamSize else Size(streamSize.height, streamSize.width)
    val upright = GlTarget()
    var oes = 0
        private set
    private lateinit var texture: SurfaceTexture
    val matrix = FloatArray(16)
    lateinit var surface: Surface
        private set

    /** Last frame's buffer timestamp, whether the last latch advanced to a new buffer, and frame count. */
    var timestamp = 0L
        private set
    var frameAdvanced = false
        private set
    var frames = 0L
        private set
    var uprightDirty = false
        private set

    fun setup(handler: Handler, allocateUpright: Boolean = true, onFrame: () -> Unit) {
        oes = IntArray(1).also { GLES30.glGenTextures(1, it, 0) }[0]
        GLES30.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oes)
        GLES30.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        if (allocateUpright) upright.allocate(uprightSize)
        texture = SurfaceTexture(oes).apply {
            setDefaultBufferSize(streamSize.width, streamSize.height)
            setOnFrameAvailableListener({ onFrame() }, handler)
        }
        surface = Surface(texture)
    }

    /** Latches the newest frame without copying to an intermediate full-res FBO (zero-copy OES path). */
    fun latchOnly() {
        val prevTs = timestamp
        texture.updateTexImage()
        texture.getTransformMatrix(matrix)
        val newTs = texture.timestamp
        frameAdvanced = (frames == 0L || newTs != prevTs)
        timestamp = newTs
        if (frameAdvanced) {
            frames++
            uprightDirty = true
        }
    }

    /** Materializes [upright] from the currently latched OES buffer if [latchOnly] deferred the copy. */
    fun ensureUpright(copy: OesCopyProgram) {
        if (!uprightDirty) return
        uprightDirty = false
        upright.bind()
        GLES30.glViewport(0, 0, uprightSize.width, uprightSize.height)
        copy.draw(oes, matrix)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
    }

    /** Latches the newest frame and copies it upright when a new camera buffer arrived. */
    fun update(copy: OesCopyProgram) {
        latchOnly()
        if (!frameAdvanced) return
        uprightDirty = false
        upright.bind()
        GLES30.glViewport(0, 0, uprightSize.width, uprightSize.height)
        copy.draw(oes, matrix)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
    }

    fun release() {
        if (::texture.isInitialized) {
            texture.setOnFrameAvailableListener(null)
            texture.release()
        }
        upright.release()
        if (oes != 0) {
            GLES30.glDeleteTextures(1, intArrayOf(oes), 0)
            oes = 0
        }
        if (::surface.isInitialized) surface.release()
    }
}

internal object GlQuad {
    private val vertices = floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f)
    private val buffer = ByteBuffer.allocateDirect(vertices.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer().apply {
        put(vertices)
        position(0)
    }

    fun draw(posLocation: Int) {
        GLES30.glEnableVertexAttribArray(posLocation)
        GLES30.glVertexAttribPointer(posLocation, 2, GLES30.GL_FLOAT, false, 8, buffer)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)
        GLES30.glDisableVertexAttribArray(posLocation)
    }
}

internal fun glProgram(vertex: String, fragment: String): Int {
    fun shader(type: Int, source: String) = GLES30.glCreateShader(type).also {
        GLES30.glShaderSource(it, source)
        GLES30.glCompileShader(it)
        val ok = IntArray(1)
        GLES30.glGetShaderiv(it, GLES30.GL_COMPILE_STATUS, ok, 0)
        if (ok[0] == 0) {
            val log = GLES30.glGetShaderInfoLog(it)
            GLES30.glDeleteShader(it)
            error("Shader: $log")
        }
    }
    val vs = shader(GLES30.GL_VERTEX_SHADER, vertex)
    val fs = try {
        shader(GLES30.GL_FRAGMENT_SHADER, fragment)
    } catch (e: Throwable) {
        GLES30.glDeleteShader(vs)
        throw e
    }
    val program = GLES30.glCreateProgram()
    GLES30.glAttachShader(program, vs)
    GLES30.glAttachShader(program, fs)
    GLES30.glLinkProgram(program)
    GLES30.glDeleteShader(vs)
    GLES30.glDeleteShader(fs)
    val ok = IntArray(1)
    GLES30.glGetProgramiv(program, GLES30.GL_LINK_STATUS, ok, 0)
    if (ok[0] == 0) {
        val log = GLES30.glGetProgramInfoLog(program)
        GLES30.glDeleteProgram(program)
        error("Program: $log")
    }
    return program
}

// Output texture coordinate -> upright coordinate (column-major mat3).
internal val IDENTITY_MAT3 = floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f)

/**
 * For the encoder: the sensor frame is the upright picture rotated back by the sensor
 * orientation (upright = sensor turned [degrees] clockwise).
 */
internal fun toSensorMat3(degrees: Int): FloatArray = when ((degrees % 360 + 360) % 360) {
    90 -> floatArrayOf(0f, -1f, 0f, 1f, 0f, 0f, 0f, 1f, 1f)   // u = y,     v = 1 - x
    180 -> floatArrayOf(-1f, 0f, 0f, 0f, -1f, 0f, 1f, 1f, 1f) // u = 1 - x, v = 1 - y
    270 -> floatArrayOf(0f, 1f, 0f, -1f, 0f, 0f, 1f, 0f, 1f)  // u = 1 - y, v = x
    else -> IDENTITY_MAT3
}

internal const val QUAD_VERTEX = """#version 300 es
precision highp float;
in vec2 aPos;
out vec2 vTc;
void main() {
    vTc = aPos * 0.5 + 0.5;
    gl_Position = vec4(aPos, 0.0, 1.0);
}"""

internal const val OES_COPY_FRAGMENT = """#version 300 es
#extension GL_OES_EGL_image_external_essl3 : require
precision highp float;
in vec2 vTc;
uniform samplerExternalOES uTex;
uniform mat4 uTexMatrix;
out vec4 color;
void main() {
    color = texture(uTex, (uTexMatrix * vec4(vTc, 0.0, 1.0)).xy);
}"""

internal const val PASSTHROUGH_2D_FRAGMENT = """#version 300 es
precision highp float;
in vec2 vTc;
uniform sampler2D uTex;
uniform mat3 uOut;
out vec4 color;
void main() {
    vec2 uv = (uOut * vec3(vTc, 1.0)).xy;
    color = texture(uTex, clamp(uv, 0.0, 1.0));
}"""
