package com.zeez.zecam.audio

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * Zero-allocation, real-time 48 kHz studio vocal & vlog sound enhancement DSP engine.
 *
 * Runs in-place on `URGENT_AUDIO` PCM chunks (`512` frames = `10.67 ms`) with `< 0.4 ms` CPU cost:
 *  1. **2nd-Order Butterworth High-Pass Filter:** 80 Hz (Indoor AC/handling) or 112 Hz (Outdoor wind).
 *  2. **3-Band Speech-Protected Adaptive Noise Reduction with Natural Ambience Floor:**
 *     Splits into Low (`< 240 Hz`), Speech Core (`240 Hz – 4.2 kHz`), and High (`> 4.2 kHz`)
 *     using stereo-linked envelope detection so the stereo field stays rock-solid. Tracks each
 *     band's adaptive noise floor continuously and computes Speech Presence Probability (`speechProb`).
 *     Applies smooth, bounded attenuation (controlled by `nrLevel`) that NEVER cuts background to
 *     unnatural 0% vacuum — preventing robotic/underwater/choppy artifacts while letting voice shine.
 *  3. **4-Band Studio Parametric EQ (RBJ Biquads):**
 *     - Warm Bass (`135–145 Hz`) for rich chest body,
 *     - Mud / Room Boxiness Cut (`320–360 Hz`),
 *     - Vocal Pop / Presence (`3.0–3.2 kHz`) for crisp upfront speech clarity,
 *     - Air High-Shelf (`9.5–10 kHz`) for natural sheen.
 *  4. **Speech-Gated Soft-Knee Vocal Compressor + Auto-Makeup:**
 *     Evens out vocal dynamics for a punchy vlog/podcast sound while gating makeup gain by
 *     `speechProb` so background noise is NEVER boosted during pauses.
 *  5. **Soft-Clip Brickwall Limiter (`-1.0 dBFS`):**
 *     Guarantees zero digital clipping/crackle even on loud laughs or close-mic speech.
 */
class AudioEnhancer(initial: AudioTuning = AudioTuning.DEFAULT) {

    @Volatile
    private var targetTuning: AudioTuning = initial
    private var appliedTuning: AudioTuning? = null
    private var configuredRate = 0
    private var configuredChannels = 0

    // Per-channel biquads (up to stereo = 2 channels).
    private val hpf = Array(MAX_CH) { Biquad() }
    private val lpLow = Array(MAX_CH) { Biquad() }     // 240 Hz crossover
    private val lpMid = Array(MAX_CH) { Biquad() }     // 4200 Hz crossover
    private val eqBass = Array(MAX_CH) { Biquad() }    // Warmth 135-145 Hz
    private val eqMud = Array(MAX_CH) { Biquad() }     // Boxiness cut 320-360 Hz
    private val eqPop = Array(MAX_CH) { Biquad() }     // Vocal presence 3.0-3.2 kHz
    private val eqAir = Array(MAX_CH) { Biquad() }     // High-shelf sparkle 9.5-10 kHz

    // Adaptive 3-band envelope & noise-floor trackers (stereo-linked).
    private var envLow = 1e-4f
    private var envMid = 1e-4f
    private var envHigh = 1e-4f
    private var floorLow = 2e-3f
    private var floorMid = 1.5e-3f
    private var floorHigh = 1.2e-3f
    private var gainLow = 1f
    private var gainMid = 1f
    private var gainHigh = 1f
    private var smoothSpeechProb = 0f

    // Soft-knee compressor envelope.
    private var compEnv = 1e-4f
    private var compGainSmooth = 1f

    // Sample-rate-dependent smoothing coefficients.
    private var envFastA = 0f
    private var envSlowA = 0f
    private var floorDownA = 0f
    private var floorUpA = 0f
    private var nrAtkA = 0f
    private var nrRelA = 0f
    private var compAtkA = 0f
    private var compRelA = 0f

    fun setTuning(tuning: AudioTuning) {
        targetTuning = tuning
    }

    fun resetState() {
        for (c in 0 until MAX_CH) {
            hpf[c].reset()
            lpLow[c].reset()
            lpMid[c].reset()
            eqBass[c].reset()
            eqMud[c].reset()
            eqPop[c].reset()
            eqAir[c].reset()
        }
        envLow = 1e-4f
        envMid = 1e-4f
        envHigh = 1e-4f
        floorLow = 2e-3f
        floorMid = 1.5e-3f
        floorHigh = 1.2e-3f
        gainLow = 1f
        gainMid = 1f
        gainHigh = 1f
        smoothSpeechProb = 0f
        compEnv = 1e-4f
        compGainSmooth = 1f
    }

    /**
     * Processes [samplesRead] interleaved 16-bit PCM samples in-place inside [pcm].
     * Called on the `URGENT_AUDIO` thread; zero heap allocations.
     */
    fun process(pcm: ShortArray, samplesRead: Int, sampleRate: Int, channels: Int) {
        val tuning = targetTuning
        if (!tuning.isEnabled || samplesRead <= 0 || channels <= 0) return
        val ch = channels.coerceAtMost(MAX_CH)
        if (tuning != appliedTuning || sampleRate != configuredRate || ch != configuredChannels) {
            reconfigure(tuning, sampleRate, ch)
        }

        val outdoor = tuning.mode == AudioTuning.Mode.OUTDOOR
        val nr = tuning.nrNorm

        // Bounded natural ambience floor (dB): NEVER cuts to -inf vacuum!
        //  - INDOOR: gentle -2.5 .. -9.0 dB so room tone stays warm & transparent.
        //  - OUTDOOR: balanced -5.5 .. -17.5 dB on Low/High, -3.5 .. -12.5 dB on Speech Core.
        val maxCutLowDb = if (outdoor) (5.5f + nr * 12.0f) else (2.5f + nr * 6.5f)
        val maxCutMidDb = if (outdoor) (3.5f + nr * 9.0f) else (1.8f + nr * 5.2f)
        val maxCutHighDb = if (outdoor) (5.5f + nr * 12.0f) else (2.5f + nr * 6.5f)
        val minGainLow = dbToLin(-maxCutLowDb)
        val minGainMid = dbToLin(-maxCutMidDb)
        val minGainHigh = dbToLin(-maxCutHighDb)

        // Soft-knee compressor parameters tuned for natural, punchy vlog voice.
        val compThreshDb = if (outdoor) -16.5f else -18.5f
        val compRatio = if (outdoor) 3.0f else 2.4f
        val compKneeDb = 6.0f
        val maxMakeupDb = if (outdoor) (2.8f + nr * 0.7f) else 2.5f

        val frames = samplesRead / ch
        var idx = 0
        for (f in 0 until frames) {
            // 1) Read normalized float samples (-1..+1) + High-Pass Filter + 3-Band split.
            var s0 = pcm[idx] * INV_SHORT_MAX
            var s1 = if (ch == 2) pcm[idx + 1] * INV_SHORT_MAX else s0

            s0 = hpf[0].process(s0)
            val low0 = lpLow[0].process(s0)
            val lowMid0 = lpMid[0].process(s0)
            val mid0 = lowMid0 - low0
            val high0 = s0 - lowMid0

            val low1: Float
            val mid1: Float
            val high1: Float
            if (ch == 2) {
                s1 = hpf[1].process(s1)
                low1 = lpLow[1].process(s1)
                val lowMid1 = lpMid[1].process(s1)
                mid1 = lowMid1 - low1
                high1 = s1 - lowMid1
            } else {
                low1 = low0
                mid1 = mid0
                high1 = high0
            }

            // 2) Stereo-linked per-band envelopes & adaptive minimum-statistics noise floor.
            val absLow = if (ch == 2) maxOf(abs(low0), abs(low1)) else abs(low0)
            val absMid = if (ch == 2) maxOf(abs(mid0), abs(mid1)) else abs(mid0)
            val absHigh = if (ch == 2) maxOf(abs(high0), abs(high1)) else abs(high0)

            envLow += (absLow - envLow) * (if (absLow > envLow) envFastA else envSlowA)
            envMid += (absMid - envMid) * (if (absMid > envMid) envFastA else envSlowA)
            envHigh += (absHigh - envHigh) * (if (absHigh > envHigh) envFastA else envSlowA)

            // Noise floor drops quickly when ambient gets quieter, rises very slowly when steady
            // (clamped so loud continuous speech never pulls the noise floor up).
            floorLow = updateNoiseFloor(floorLow, envLow, maxFloor = 0.09f)
            floorMid = updateNoiseFloor(floorMid, envMid, maxFloor = 0.06f)
            floorHigh = updateNoiseFloor(floorHigh, envHigh, maxFloor = 0.05f)

            // 3) Speech Presence Probability (protects human voice formants 240Hz-4.2kHz).
            val snrMid = envMid / (floorMid + 1e-5f)
            val snrLow = envLow / (floorLow + 1e-5f)
            val snrHigh = envHigh / (floorHigh + 1e-5f)
            // Wind blasts have strong low energy relative to speech core; real human speech has
            // strong mid-band SNR and balanced mid-to-low ratio.
            val windGuard = if (outdoor && envLow > envMid * 2.4f && snrMid < 2.2f) 0.35f else 1.0f
            val rawSpeech = smoothstep(1.35f, 3.6f, snrMid) * windGuard
            smoothSpeechProb += (rawSpeech - smoothSpeechProb) * (if (rawSpeech > smoothSpeechProb) nrAtkA else nrRelA)

            // Per-band target gains: speech presence opens ALL bands smoothly (especially Mid & Low
            // vocal warmth), while idle/noise pauses glide gently to the natural ambience floor.
            val targetLow = minGainLow + (1f - minGainLow) * maxOf(smoothSpeechProb * 0.96f, smoothstep(1.8f, 4.5f, snrLow) * 0.65f)
            val targetMid = minGainMid + (1f - minGainMid) * maxOf(smoothSpeechProb, smoothstep(1.4f, 3.4f, snrMid))
            val targetHigh = minGainHigh + (1f - minGainHigh) * maxOf(smoothSpeechProb * 0.92f, smoothstep(1.7f, 4.2f, snrHigh) * 0.70f)

            gainLow += (targetLow - gainLow) * (if (targetLow > gainLow) nrAtkA else nrRelA)
            gainMid += (targetMid - gainMid) * (if (targetMid > gainMid) nrAtkA else nrRelA)
            gainHigh += (targetHigh - gainHigh) * (if (targetHigh > gainHigh) nrAtkA else nrRelA)

            // Recombine denoised bands.
            var out0 = low0 * gainLow + mid0 * gainMid + high0 * gainHigh
            var out1 = if (ch == 2) (low1 * gainLow + mid1 * gainMid + high1 * gainHigh) else out0

            // 4) 4-Band Studio Parametric Vocal EQ (Warm Bass + Mud Cut + Vocal Pop + Air).
            out0 = eqAir[0].process(eqPop[0].process(eqMud[0].process(eqBass[0].process(out0))))
            if (ch == 2) {
                out1 = eqAir[1].process(eqPop[1].process(eqMud[1].process(eqBass[1].process(out1))))
            }

            // 5) Speech-Gated Soft-Knee Vocal Compressor (makes voice pop & steady without pumping noise).
            val peak = if (ch == 2) maxOf(abs(out0), abs(out1)) else abs(out0)
            compEnv += (peak - compEnv) * (if (peak > compEnv) compAtkA else compRelA)
            val envDb = linToDb(compEnv)
            val overDb = envDb - compThreshDb
            val reductionDb = when {
                overDb <= -compKneeDb * 0.5f -> 0f
                overDb < compKneeDb * 0.5f -> {
                    val x = overDb + compKneeDb * 0.5f
                    ((1f / compRatio) - 1f) * (x * x) / (2f * compKneeDb)
                }
                else -> (1f / compRatio - 1f) * overDb
            }
            // Makeup gain rises ONLY with speech presence so pauses remain quiet and clean.
            val makeupDb = maxMakeupDb * smoothSpeechProb
            val targetCompGain = dbToLin(reductionDb + makeupDb)
            compGainSmooth += (targetCompGain - compGainSmooth) * (if (targetCompGain < compGainSmooth) compAtkA else compRelA)

            out0 *= compGainSmooth
            if (ch == 2) out1 *= compGainSmooth

            // 6) Soft-Clip Brickwall Limiter (-1.0 dBFS ceiling = 0.891) -> zero crackle/clipping.
            out0 = softLimit(out0)
            pcm[idx] = floatToShort(out0)
            if (ch == 2) {
                out1 = softLimit(out1)
                pcm[idx + 1] = floatToShort(out1)
            }
            idx += ch
        }
    }

    private fun reconfigure(tuning: AudioTuning, sampleRate: Int, channels: Int) {
        val sr = sampleRate.coerceAtLeast(8000).toDouble()
        val modeChanged = appliedTuning?.mode != tuning.mode || configuredRate != sampleRate
        val outdoor = tuning.mode == AudioTuning.Mode.OUTDOOR

        // Time constants (exponential 1-pole coefficients).
        envFastA = alphaForMs(4.0, sr)
        envSlowA = alphaForMs(65.0, sr)
        floorDownA = alphaForMs(90.0, sr)
        floorUpA = alphaForMs(2400.0, sr)
        nrAtkA = alphaForMs(if (outdoor) 5.5 else 7.0, sr)
        nrRelA = alphaForMs(if (outdoor) 210.0 else 250.0, sr)
        compAtkA = alphaForMs(if (outdoor) 6.0 else 8.0, sr)
        compRelA = alphaForMs(if (outdoor) 115.0 else 135.0, sr)

        val hpfHz = if (outdoor) 112.0 else 80.0
        val bassFreq = if (outdoor) 145.0 else 135.0
        val bassGain = (if (outdoor) 2.5 else 3.0) + tuning.bassAdj * 4.0
        val mudFreq = if (outdoor) 320.0 else 360.0
        val mudGain = if (outdoor) -1.5 else -2.5
        val popFreq = if (outdoor) 3000.0 else 3200.0
        val popGain = (if (outdoor) 3.5 else 3.0) + tuning.vocalAdj * 4.0
        val airFreq = if (outdoor) 9500.0 else 10000.0
        val airGain = (if (outdoor) 0.8 else 1.5) + tuning.vocalAdj * 1.2

        for (c in 0 until channels) {
            hpf[c].setHighPass(sr, hpfHz, 0.7071)
            lpLow[c].setLowPass(sr, 240.0, 0.7071)
            lpMid[c].setLowPass(sr, 4200.0, 0.7071)
            eqBass[c].setPeaking(sr, bassFreq, 0.85, bassGain)
            eqMud[c].setPeaking(sr, mudFreq, 1.20, mudGain)
            eqPop[c].setPeaking(sr, popFreq, 1.00, popGain)
            eqAir[c].setHighShelf(sr, airFreq, 0.7071, airGain)
        }
        if (modeChanged && configuredRate != sampleRate) {
            resetState()
        }
        appliedTuning = tuning
        configuredRate = sampleRate
        configuredChannels = channels
    }

    private fun updateNoiseFloor(floor: Float, env: Float, maxFloor: Float): Float {
        val next = if (env < floor) {
            floor + (env - floor) * floorDownA
        } else {
            // Only let floor creep upward if signal isn't way above floor (speech protection).
            val capped = minOf(env, floor * 1.35f + 0.002f)
            floor + (capped - floor) * floorUpA
        }
        return next.coerceIn(1e-4f, maxFloor)
    }

    private fun softLimit(x: Float): Float {
        val a = abs(x)
        if (a <= LIMIT_KNEE) return x
        val sign = if (x >= 0f) 1f else -1f
        val excess = (a - LIMIT_KNEE) / (LIMIT_CEIL - LIMIT_KNEE)
        return sign * (LIMIT_KNEE + (LIMIT_CEIL - LIMIT_KNEE) * tanh(excess))
    }

    private fun floatToShort(x: Float): Short =
        (x.coerceIn(-1f, 1f) * 32767f).toInt().coerceIn(-32768, 32767).toShort()

    private fun alphaForMs(ms: Double, sr: Double): Float =
        (1.0 - exp(-1.0 / (ms * 0.001 * sr))).toFloat()

    private fun dbToLin(db: Float): Float = 10.0.pow(db / 20.0).toFloat()

    private fun linToDb(lin: Float): Float = (8.6858896f * ln(lin.coerceAtLeast(1e-6f)))

    private fun smoothstep(edge0: Float, edge1: Float, x: Float): Float {
        val t = ((x - edge0) / (edge1 - edge0)).coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
    }

    /** Direct Form II Transposed Biquad filter (numerically clean & glitch-free on live changes). */
    private class Biquad {
        private var b0 = 1.0
        private var b1 = 0.0
        private var b2 = 0.0
        private var a1 = 0.0
        private var a2 = 0.0
        private var z1 = 0.0
        private var z2 = 0.0

        fun reset() {
            z1 = 0.0
            z2 = 0.0
        }

        fun process(x: Float): Float {
            val xd = x.toDouble()
            val y = b0 * xd + z1
            z1 = b1 * xd - a1 * y + z2
            z2 = b2 * xd - a2 * y
            return y.toFloat()
        }

        fun setHighPass(sr: Double, freq: Double, q: Double) {
            val w0 = 2.0 * PI * freq / sr
            val c = cos(w0)
            val alpha = sin(w0) / (2.0 * q)
            val a0 = 1.0 + alpha
            b0 = ((1.0 + c) * 0.5) / a0
            b1 = -(1.0 + c) / a0
            b2 = ((1.0 + c) * 0.5) / a0
            a1 = (-2.0 * c) / a0
            a2 = (1.0 - alpha) / a0
        }

        fun setLowPass(sr: Double, freq: Double, q: Double) {
            val w0 = 2.0 * PI * freq / sr
            val c = cos(w0)
            val alpha = sin(w0) / (2.0 * q)
            val a0 = 1.0 + alpha
            b0 = ((1.0 - c) * 0.5) / a0
            b1 = (1.0 - c) / a0
            b2 = ((1.0 - c) * 0.5) / a0
            a1 = (-2.0 * c) / a0
            a2 = (1.0 - alpha) / a0
        }

        fun setPeaking(sr: Double, freq: Double, q: Double, gainDb: Double) {
            val a = 10.0.pow(gainDb / 40.0)
            val w0 = 2.0 * PI * freq / sr
            val c = cos(w0)
            val alpha = sin(w0) / (2.0 * q)
            val a0 = 1.0 + alpha / a
            b0 = (1.0 + alpha * a) / a0
            b1 = (-2.0 * c) / a0
            b2 = (1.0 - alpha * a) / a0
            a1 = (-2.0 * c) / a0
            a2 = (1.0 - alpha / a) / a0
        }

        fun setHighShelf(sr: Double, freq: Double, q: Double, gainDb: Double) {
            val a = 10.0.pow(gainDb / 40.0)
            val w0 = 2.0 * PI * freq / sr
            val c = cos(w0)
            val alpha = sin(w0) / (2.0 * q)
            val twoSqrtAAlpha = 2.0 * sqrt(a) * alpha
            val a0 = (a + 1.0) - (a - 1.0) * c + twoSqrtAAlpha
            b0 = (a * ((a + 1.0) + (a - 1.0) * c + twoSqrtAAlpha)) / a0
            b1 = (-2.0 * a * ((a - 1.0) + (a + 1.0) * c)) / a0
            b2 = (a * ((a + 1.0) + (a - 1.0) * c - twoSqrtAAlpha)) / a0
            a1 = (2.0 * ((a - 1.0) - (a + 1.0) * c)) / a0
            a2 = ((a + 1.0) - (a - 1.0) * c - twoSqrtAAlpha) / a0
        }
    }

    private companion object {
        const val MAX_CH = 2
        const val INV_SHORT_MAX = 1f / 32768f
        const val LIMIT_KNEE = 0.75f  // ~ -2.5 dBFS
        const val LIMIT_CEIL = 0.891f // -1.0 dBFS true-peak safety ceiling
    }
}
