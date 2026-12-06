package com.zeez.zecam.gl

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.SystemClock
import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.sin
import kotlin.math.tanh

/**
 * Real-time GPU Gyroscope EIS (with per-scanline rolling-shutter dewarp & OIS-safe band-pass
 * filtering) + 360-degree 1x Horizon Lock.
 *
 * - On lenses WITHOUT hardware OIS (0.6x ultra-wide): full-band 200 Hz high-pass gyro stabilization
 *   across pitch, yaw, and roll with per-scanline rolling-shutter interpolation.
 * - On lenses WITH hardware OIS (1x, 5x in dual-lens mode): hardware OIS already absorbs high-freq
 *   micro-tremor (> 2 Hz), so pitch/yaw gyro is band-pass filtered (0.35..1.9 Hz) to smooth walking
 *   sway without ever fighting OIS, while Z-roll (which OIS cannot stabilize) gets full-band gyro.
 * - In [Mode.HORIZON_LOCK_ONLY] (paired with MediaTek Hardware `PREVIEW_STABILIZATION` on 1x):
 *   Hardware EIS handles pitch/yaw + rolling shutter with zero jelly, while 200 Hz gyro + gravity
 *   anchor locks the horizon dead-level across a full 360-degree rotation.
 */
class GyroStabilizer(context: Context) : SensorEventListener {

    enum class Mode {
        OFF,
        EIS,
        HORIZON_LOCK_ONLY,
    }

    private val sensorManager = context.getSystemService(SensorManager::class.java)
    private val gyro: Sensor? = sensorManager?.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
    private val gravitySensor: Sensor? = sensorManager?.getDefaultSensor(Sensor.TYPE_GRAVITY)
    private val rotSensor: Sensor? = if (gravitySensor == null) {
        sensorManager?.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)
            ?: sensorManager?.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
    } else {
        null
    }

    @Volatile
    private var mode = Mode.OFF
    private var gyroRegistered = false
    private var anchorRegistered = false

    private val lock = Any()
    private var lastGyroTsNs = 0L
    // Full-band high-pass gyro angles (radians) for non-OIS lenses & Z-roll.
    private var angleX = 0f
    private var angleY = 0f
    private var angleZ = 0f
    // Band-pass (smoothed) pitch/yaw angles for OIS lenses so GPU EIS never fights hardware OIS.
    private var oisAngleX = 0f
    private var oisAngleY = 0f

    // 200 Hz gyro-driven horizon roll anchored to gravity (full -PI..PI 360 deg).
    private val rotMatrix = FloatArray(9)
    private var horizonRoll = 0f
    private var hasHorizon = false

    // Timestamped 200 Hz ring buffer (~320 ms) for per-scanline rolling-shutter lookup.
    private val histTs = LongArray(HIST_SIZE)
    private val histAx = FloatArray(HIST_SIZE)
    private val histAy = FloatArray(HIST_SIZE)
    private val histAz = FloatArray(HIST_SIZE)
    private val histOisX = FloatArray(HIST_SIZE)
    private val histOisY = FloatArray(HIST_SIZE)
    private val histRoll = FloatArray(HIST_SIZE)
    private var histHead = 0
    private var histCount = 0

    // Reusable lookup scratch (only touched inside sampleScanline on the single GL thread).
    private val scratchStart = FloatArray(6)
    private val scratchEnd = FloatArray(6)

    val isAvailable: Boolean
        get() = gyro != null

    val isHorizonLockAvailable: Boolean
        get() = gyro != null && (gravitySensor != null || rotSensor != null)

    fun setMode(newMode: Mode) {
        if (mode == newMode) return
        mode = newMode
        val needGyro = newMode != Mode.OFF
        val needAnchor = newMode == Mode.HORIZON_LOCK_ONLY
        if (needGyro) registerGyro() else unregisterGyro()
        if (needAnchor) registerAnchor() else unregisterAnchor()
        if (newMode == Mode.OFF) reset()
    }

    fun reset() {
        synchronized(lock) {
            lastGyroTsNs = 0L
            angleX = 0f
            angleY = 0f
            angleZ = 0f
            oisAngleX = 0f
            oisAngleY = 0f
            horizonRoll = 0f
            hasHorizon = false
            histHead = 0
            histCount = 0
        }
    }

    fun release() {
        mode = Mode.OFF
        unregisterGyro()
        unregisterAnchor()
        reset()
    }

    private fun registerGyro() {
        if (gyroRegistered || gyro == null) return
        gyroRegistered = registerSafe(gyro)
    }

    private fun unregisterGyro() {
        if (!gyroRegistered || gyro == null) return
        sensorManager?.unregisterListener(this, gyro)
        gyroRegistered = false
        synchronized(lock) {
            lastGyroTsNs = 0L
            angleX = 0f
            angleY = 0f
            angleZ = 0f
            oisAngleX = 0f
            oisAngleY = 0f
            histHead = 0
            histCount = 0
        }
    }

    private fun registerAnchor() {
        val anchor = gravitySensor ?: rotSensor ?: return
        if (anchorRegistered) return
        synchronized(lock) { hasHorizon = false }
        anchorRegistered = registerSafe(anchor)
    }

    private fun unregisterAnchor() {
        val anchor = gravitySensor ?: rotSensor ?: return
        if (!anchorRegistered) return
        sensorManager?.unregisterListener(this, anchor)
        anchorRegistered = false
        synchronized(lock) {
            horizonRoll = 0f
            hasHorizon = false
        }
    }

    /** 200 Hz (5000 us) is the max Android 12+ rate without HIGH_SAMPLING_RATE_SENSORS. */
    private fun registerSafe(sensor: Sensor): Boolean = runCatching {
        sensorManager?.registerListener(this, sensor, SENSOR_PERIOD_US) == true
    }.getOrElse {
        runCatching {
            sensorManager?.registerListener(this, sensor, SensorManager.SENSOR_DELAY_GAME) == true
        }.getOrDefault(false)
    }

    override fun onSensorChanged(event: SensorEvent) {
        val curMode = mode
        if (curMode == Mode.OFF) return
        when (event.sensor.type) {
            Sensor.TYPE_GYROSCOPE -> {
                val ts = event.timestamp
                synchronized(lock) {
                    if (lastGyroTsNs == 0L) {
                        lastGyroTsNs = ts
                        pushHistoryLocked(ts)
                        return
                    }
                    val dt = ((ts - lastGyroTsNs) * 1e-9f).coerceIn(0f, MAX_DT_SEC)
                    lastGyroTsNs = ts
                    if (dt <= 0f) return
                    val decay = exp(-dt / HP_TAU_SEC)
                    angleX = (angleX + event.values[0] * dt) * decay
                    angleY = (angleY + event.values[1] * dt) * decay
                    angleZ = (angleZ + event.values[2] * dt) * decay
                    // Low-pass smooth pitch/yaw for OIS lenses so > 2 Hz tremors stay untouched for OIS.
                    val lpAlpha = 1f - exp(-dt / OIS_LP_TAU_SEC)
                    oisAngleX += (angleX - oisAngleX) * lpAlpha
                    oisAngleY += (angleY - oisAngleY) * lpAlpha
                    if (hasHorizon) {
                        horizonRoll = wrapAngle(horizonRoll + event.values[2] * dt)
                    }
                    pushHistoryLocked(ts)
                }
            }
            Sensor.TYPE_GRAVITY -> {
                val gx = event.values[0]
                val gy = event.values[1]
                if (hypot(gx, gy) < GRAVITY_MIN_MAG) return
                val gravRoll = atan2(gx, gy)
                synchronized(lock) {
                    if (!hasHorizon) {
                        horizonRoll = gravRoll
                        hasHorizon = true
                    } else {
                        val err = wrapAngle(gravRoll - horizonRoll)
                        horizonRoll = wrapAngle(horizonRoll + err * GRAVITY_DRIFT_ALPHA)
                    }
                }
            }
            Sensor.TYPE_GAME_ROTATION_VECTOR, Sensor.TYPE_ROTATION_VECTOR -> {
                SensorManager.getRotationMatrixFromVector(rotMatrix, event.values)
                val upX = rotMatrix[6]
                val upY = rotMatrix[7]
                if (hypot(upX, upY) < ROT_MIN_MAG) return
                val gravRoll = atan2(upX, upY)
                synchronized(lock) {
                    if (!hasHorizon) {
                        horizonRoll = gravRoll
                        hasHorizon = true
                    } else {
                        val err = wrapAngle(gravRoll - horizonRoll)
                        horizonRoll = wrapAngle(horizonRoll + err * GRAVITY_DRIFT_ALPHA)
                    }
                }
            }
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

    private fun pushHistoryLocked(ts: Long) {
        histTs[histHead] = ts
        histAx[histHead] = angleX
        histAy[histHead] = angleY
        histAz[histHead] = angleZ
        histOisX[histHead] = oisAngleX
        histOisY[histHead] = oisAngleY
        histRoll[histHead] = horizonRoll
        histHead = (histHead + 1) % HIST_SIZE
        if (histCount < HIST_SIZE) histCount++
    }

    private fun lookupLocked(targetBootNs: Long, outState: FloatArray) {
        if (histCount < 2) {
            outState[0] = angleX
            outState[1] = angleY
            outState[2] = angleZ
            outState[3] = oisAngleX
            outState[4] = oisAngleY
            outState[5] = horizonRoll
            return
        }
        val oldestIdx = (histHead - histCount + HIST_SIZE) % HIST_SIZE
        val newestIdx = (histHead - 1 + HIST_SIZE) % HIST_SIZE
        if (targetBootNs <= histTs[oldestIdx]) {
            outState[0] = histAx[oldestIdx]
            outState[1] = histAy[oldestIdx]
            outState[2] = histAz[oldestIdx]
            outState[3] = histOisX[oldestIdx]
            outState[4] = histOisY[oldestIdx]
            outState[5] = histRoll[oldestIdx]
            return
        }
        if (targetBootNs >= histTs[newestIdx]) {
            outState[0] = histAx[newestIdx]
            outState[1] = histAy[newestIdx]
            outState[2] = histAz[newestIdx]
            outState[3] = histOisX[newestIdx]
            outState[4] = histOisY[newestIdx]
            outState[5] = histRoll[newestIdx]
            return
        }
        var hi = newestIdx
        var steps = 1
        while (steps < histCount) {
            val lo = (hi - 1 + HIST_SIZE) % HIST_SIZE
            if (histTs[lo] <= targetBootNs) {
                val span = (histTs[hi] - histTs[lo]).coerceAtLeast(1L)
                val t = ((targetBootNs - histTs[lo]).toFloat() / span.toFloat()).coerceIn(0f, 1f)
                outState[0] = histAx[lo] + (histAx[hi] - histAx[lo]) * t
                outState[1] = histAy[lo] + (histAy[hi] - histAy[lo]) * t
                outState[2] = histAz[lo] + (histAz[hi] - histAz[lo]) * t
                outState[3] = histOisX[lo] + (histOisX[hi] - histOisX[lo]) * t
                outState[4] = histOisY[lo] + (histOisY[hi] - histOisY[lo]) * t
                val dr = wrapAngle(histRoll[hi] - histRoll[lo])
                outState[5] = wrapAngle(histRoll[lo] + dr * t)
                return
            }
            hi = lo
            steps++
        }
    }

    /**
     * Writes `[shiftStartU, shiftStartV, shiftEndU, shiftEndV, cosStart, sinStart, cosEnd, sinEnd, cropScale]`
     * into [out] (length >= 9) synced to the first & last sensor readout rows for zero-jelly
     * rolling-shutter compensation.
     */
    fun sampleScanline(
        frameTimestampNs: Long,
        exposureNs: Long,
        readoutNs: Long,
        zoom: Float,
        hasOis: Boolean,
        out: FloatArray,
    ) {
        val curMode = mode
        if (curMode == Mode.OFF) {
            setIdentity(out)
            return
        }

        val nowBoot = SystemClock.elapsedRealtimeNanos()
        val nowMono = System.nanoTime()
        val ageBoot = nowBoot - frameTimestampNs
        val ageMono = nowMono - frameTimestampNs
        val frameAgeNs = when {
            ageBoot in MIN_VALID_AGE_NS..MAX_VALID_AGE_NS -> ageBoot
            ageMono in MIN_VALID_AGE_NS..MAX_VALID_AGE_NS -> ageMono
            else -> DEFAULT_FRAME_LAG_NS
        }
        val halfExp = (exposureNs / 2L).coerceIn(0L, 16_000_000L)
        val tStart = nowBoot - frameAgeNs + halfExp
        val tEnd = tStart + readoutNs

        val hReady: Boolean
        synchronized(lock) {
            hReady = hasHorizon
            lookupLocked(tStart, scratchStart)
            lookupLocked(tEnd, scratchEnd)
        }

        when (curMode) {
            Mode.OFF -> setIdentity(out)
            Mode.EIS -> {
                if (gyro == null) {
                    setIdentity(out)
                    return
                }
                // Non-OIS UW (0.6x) gets full-band gyro; OIS lenses (1x/5x) use band-pass smoothed
                // pitch/yaw so high-freq micro-shake stays 100% with OIS (zero jitter / zero jelly).
                val effZoom = zoom.coerceIn(0.55f, 3.0f)
                val xyGain = when {
                    !hasOis -> NO_OIS_COMP_GAIN
                    zoom >= 3.5f -> TELE_OIS_COMP_GAIN
                    else -> MAIN_OIS_COMP_GAIN
                }
                val startAx = if (hasOis) scratchStart[3] else scratchStart[0]
                val startAy = if (hasOis) scratchStart[4] else scratchStart[1]
                val endAx = if (hasOis) scratchEnd[3] else scratchEnd[0]
                val endAy = if (hasOis) scratchEnd[4] else scratchEnd[1]

                val u0 = startAy * (effZoom / FOV_X_1X_RAD) * xyGain
                val v0 = -startAx * (effZoom / FOV_Y_1X_RAD) * xyGain
                val u1 = endAy * (effZoom / FOV_X_1X_RAD) * xyGain
                val v1 = -endAx * (effZoom / FOV_Y_1X_RAD) * xyGain

                val r0 = MAX_ROLL_RAD * tanh((scratchStart[2] * ROLL_COMP_GAIN) / MAX_ROLL_RAD)
                val r1 = MAX_ROLL_RAD * tanh((scratchEnd[2] * ROLL_COMP_GAIN) / MAX_ROLL_RAD)

                out[0] = MAX_SHIFT_U * tanh(u0 / MAX_SHIFT_U)
                out[1] = MAX_SHIFT_V * tanh(v0 / MAX_SHIFT_V)
                out[2] = MAX_SHIFT_U * tanh(u1 / MAX_SHIFT_U)
                out[3] = MAX_SHIFT_V * tanh(v1 / MAX_SHIFT_V)
                out[4] = cos(r0)
                out[5] = sin(r0)
                out[6] = cos(r1)
                out[7] = sin(r1)
                out[8] = EIS_CROP_SCALE
            }
            Mode.HORIZON_LOCK_ONLY -> {
                // Hardware PREVIEW_STABILIZATION already stabilized X/Y + de-warped rolling shutter.
                // Apply pure 200 Hz gyro+gravity roll lock at exact mid-frame exposure timestamp.
                val midRoll = if (hReady) {
                    val dr = wrapAngle(scratchEnd[5] - scratchStart[5])
                    wrapAngle(scratchStart[5] + dr * 0.5f)
                } else {
                    0f
                }
                val c = cos(midRoll)
                val s = sin(midRoll)
                out[0] = 0f
                out[1] = 0f
                out[2] = 0f
                out[3] = 0f
                out[4] = c
                out[5] = s
                out[6] = c
                out[7] = s
                out[8] = HLOCK_CROP_SCALE
            }
        }
    }

    private fun setIdentity(out: FloatArray) {
        out[0] = 0f; out[1] = 0f; out[2] = 0f; out[3] = 0f
        out[4] = 1f; out[5] = 0f; out[6] = 1f; out[7] = 0f
        out[8] = 1f
    }

    private fun wrapAngle(a: Float): Float {
        var r = a
        val pi = PI.toFloat()
        val twoPi = 2f * pi
        while (r > pi) r -= twoPi
        while (r < -pi) r += twoPi
        return r
    }

    private companion object {
        const val SENSOR_PERIOD_US = 5_000 // 200 Hz
        const val HIST_SIZE = 64
        const val MAX_DT_SEC = 0.05f
        const val MIN_VALID_AGE_NS = 2_000_000L
        const val MAX_VALID_AGE_NS = 120_000_000L
        const val DEFAULT_FRAME_LAG_NS = 32_000_000L
        // High-pass cutoff (~0.33 Hz): cancels shake while keeping intentional pans fluid.
        const val HP_TAU_SEC = 0.48f
        // Low-pass cutoff (~1.9 Hz) for OIS lenses: leaves > 2 Hz tremor to optical OIS.
        const val OIS_LP_TAU_SEC = 0.085f
        // Portrait 9:16 1x FOV in radians.
        const val FOV_X_1X_RAD = 0.77f
        const val FOV_Y_1X_RAD = 1.25f
        const val NO_OIS_COMP_GAIN = 0.85f
        const val MAIN_OIS_COMP_GAIN = 0.58f
        const val TELE_OIS_COMP_GAIN = 0.35f
        const val ROLL_COMP_GAIN = 0.90f
        // Subtle 1.18x EIS crop: verified zero border clamping at max shift + roll on 9:16 frames.
        const val EIS_CROP_SCALE = 0.85f
        const val MAX_SHIFT_U = 0.048f
        const val MAX_SHIFT_V = 0.062f
        const val MAX_ROLL_RAD = 0.036f // ~2.06 deg
        // 360-degree Horizon Lock on 9:16 portrait (exact inscribed worst-case at 45 deg = 0.509).
        const val HLOCK_CROP_SCALE = 0.504f
        const val GRAVITY_MIN_MAG = 2.5f
        const val ROT_MIN_MAG = 0.25f
        const val GRAVITY_DRIFT_ALPHA = 0.03f
    }
}
