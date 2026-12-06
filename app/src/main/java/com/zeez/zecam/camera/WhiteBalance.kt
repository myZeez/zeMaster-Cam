package com.zeez.zecam.camera

import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.params.ColorSpaceTransform
import android.hardware.camera2.params.RggbChannelVector
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.roundToInt

/**
 * Converts a colour temperature to sensor white-balance gains using the sensor's own
 * calibration (the same XYZ->camera colour matrices a DNG file carries), so the result
 * matches what the camera itself considers neutral at that temperature.
 */
class WhiteBalance private constructor(
    private val colorMatrix1: FloatArray,
    private val colorMatrix2: FloatArray?,
    private val calibration1: FloatArray,
    private val calibration2: FloatArray,
    private val illuminant1Kelvin: Float,
    private val illuminant2Kelvin: Float,
) {

    // Precomputed ln(red / blue) for MIN_KELVIN..MAX_KELVIN in ESTIMATE_STEP increments, so
    // estimateKelvin() allocates nothing on the camera preview callback.
    private val logRatioTable: FloatArray = FloatArray((MAX_KELVIN - MIN_KELVIN) / ESTIMATE_STEP + 1) { i ->
        val g = gainsFor(MIN_KELVIN + i * ESTIMATE_STEP)
        ln(g.red / g.blue)
    }

    fun gainsFor(kelvin: Int): RggbChannelVector {
        val neutral = cameraNeutral(kelvin.toFloat())
        val red = neutral[1] / neutral[0]
        val blue = neutral[1] / neutral[2]
        // Keep every gain >= 1 so no channel is pulled below the sensor's white level.
        val scale = 1f / minOf(red, 1f, blue)
        return RggbChannelVector(red * scale, scale, scale, blue * scale)
    }

    /** Inverse of [gainsFor]: the temperature whose red/blue balance best matches [gains]. */
    fun estimateKelvin(gains: RggbChannelVector): Int {
        if (gains.red <= 0f || gains.blue <= 0f) return 5500
        val target = ln(gains.red / gains.blue)
        var bestIndex = 0
        var bestError = Float.MAX_VALUE
        for (i in logRatioTable.indices) {
            val error = abs(logRatioTable[i] - target)
            if (error < bestError) {
                bestError = error
                bestIndex = i
            }
        }
        val best = MIN_KELVIN + bestIndex * ESTIMATE_STEP
        return (best / 100f).roundToInt() * 100
    }

    private fun cameraNeutral(kelvin: Float): FloatArray {
        val w = matrix1Weight(kelvin)
        val cm = blend(colorMatrix1, colorMatrix2 ?: colorMatrix1, w)
        val cc = blend(calibration1, calibration2, w)
        return multiply(cc, multiply(cm, kelvinToXyz(kelvin)))
    }

    private fun matrix1Weight(kelvin: Float): Float {
        if (colorMatrix2 == null || illuminant1Kelvin == illuminant2Kelvin) return 1f
        val w = (1f / kelvin - 1f / illuminant2Kelvin) / (1f / illuminant1Kelvin - 1f / illuminant2Kelvin)
        return w.coerceIn(0f, 1f)
    }

    companion object {
        const val MIN_KELVIN = 2000
        const val MAX_KELVIN = 10000
        private const val ESTIMATE_STEP = 50

        private val IDENTITY = floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f)

        fun from(chars: CameraCharacteristics): WhiteBalance? {
            val cm1 = chars.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM1) ?: return null
            val illuminant1 = chars.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT1) ?: return null
            val illuminant2 = chars.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT2)?.toInt()
            val cm2 = if (illuminant2 != null) chars.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM2) else null
            val cc1 = chars.get(CameraCharacteristics.SENSOR_CALIBRATION_TRANSFORM1)?.toFloats() ?: IDENTITY
            val cc2 = chars.get(CameraCharacteristics.SENSOR_CALIBRATION_TRANSFORM2)?.toFloats() ?: cc1

            val t1 = illuminantKelvin(illuminant1)
            return WhiteBalance(
                colorMatrix1 = cm1.toFloats(),
                colorMatrix2 = cm2?.toFloats(),
                calibration1 = cc1,
                calibration2 = cc2,
                illuminant1Kelvin = t1,
                illuminant2Kelvin = if (cm2 != null) illuminantKelvin(illuminant2!!) else t1,
            )
        }

        private fun ColorSpaceTransform.toFloats() =
            FloatArray(9) { i -> getElement(i % 3, i / 3).toFloat() }

        private fun illuminantKelvin(code: Int): Float = when (code) {
            CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_STANDARD_A,
            CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_TUNGSTEN -> 2856f
            CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_ISO_STUDIO_TUNGSTEN -> 3200f
            CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_WHITE_FLUORESCENT -> 3450f
            CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_FLUORESCENT,
            CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_COOL_WHITE_FLUORESCENT -> 4150f
            CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_STANDARD_B -> 4874f
            CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_DAY_WHITE_FLUORESCENT -> 5000f
            CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_D50 -> 5003f
            CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_DAYLIGHT,
            CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_FLASH,
            CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_FINE_WEATHER -> 5500f
            CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_D55 -> 5503f
            CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_DAYLIGHT_FLUORESCENT -> 6430f
            CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_CLOUDY_WEATHER -> 6500f
            CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_D65 -> 6504f
            CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_STANDARD_C -> 6774f
            CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_D75 -> 7504f
            CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_SHADE -> 7500f
            else -> 5000f
        }

        /** CIE XYZ (Y = 1) of the Planckian locus, Kim et al. cubic-spline approximation. */
        private fun kelvinToXyz(kelvin: Float): FloatArray {
            val t = kelvin.toDouble().coerceIn(1667.0, 25000.0)
            val t2 = t * t
            val t3 = t2 * t
            val x = if (t <= 4000) {
                -0.2661239e9 / t3 - 0.2343589e6 / t2 + 0.8776956e3 / t + 0.179910
            } else {
                -3.0258469e9 / t3 + 2.1070379e6 / t2 + 0.2226347e3 / t + 0.240390
            }
            val x2 = x * x
            val x3 = x2 * x
            val y = when {
                t <= 2222 -> -1.1063814 * x3 - 1.34811020 * x2 + 2.18555832 * x - 0.20219683
                t <= 4000 -> -0.9549476 * x3 - 1.37418593 * x2 + 2.09137015 * x - 0.16748867
                else -> 3.0817580 * x3 - 5.87338670 * x2 + 3.75112997 * x - 0.37001483
            }
            return floatArrayOf((x / y).toFloat(), 1f, ((1 - x - y) / y).toFloat())
        }

        private fun blend(a: FloatArray, b: FloatArray, wA: Float) =
            FloatArray(9) { i -> a[i] * wA + b[i] * (1f - wA) }

        private fun multiply(m: FloatArray, v: FloatArray) = FloatArray(3) { r ->
            m[r * 3] * v[0] + m[r * 3 + 1] * v[1] + m[r * 3 + 2] * v[2]
        }
    }
}
