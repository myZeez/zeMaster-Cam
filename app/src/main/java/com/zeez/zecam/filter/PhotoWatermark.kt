package com.zeez.zecam.filter

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Typeface
import android.os.SystemClock
import android.util.Log
import androidx.annotation.StringRes
import androidx.exifinterface.media.ExifInterface
import com.zeez.zecam.R
import com.zeez.zecam.hdr.ExifCopier
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Renders 3 trending smartphone gallery-frame watermark styles onto captured photos:
 *  1. [Style.CLASSIC] — Xiaomi × Leica / Hasselblad crisp pure-white bottom bar
 *  2. [Style.DARK]    — Leica Dark / ZEISS matte charcoal-black editorial bezel & footer
 *  3. [Style.FILM]    — Archival warm-paper 4-side Polaroid / Fujifilm art border (centered)
 *
 * Pixels are rotated physically upright before rendering, then saved with
 * [ExifInterface.ORIENTATION_NORMAL] so the frame is always right-side up at the bottom.
 */
object PhotoWatermark {

    private const val TAG = "zeMaster"
    private const val JPEG_QUALITY = 95

    enum class Style(
        val prefKey: String,
        @param:StringRes val chipLabelRes: Int,
        @param:StringRes val toastRes: Int,
    ) {
        NONE("none", R.string.watermark_off, R.string.watermark_off_toast),
        CLASSIC("classic", R.string.watermark_classic, R.string.watermark_classic_toast),
        DARK("dark", R.string.watermark_dark, R.string.watermark_dark_toast),
        FILM("film", R.string.watermark_film, R.string.watermark_film_toast);

        fun next(): Style = entries[(ordinal + 1) % entries.size]

        companion object {
            fun fromPrefKey(key: String?): Style = entries.firstOrNull { it.prefKey == key } ?: CLASSIC
        }
    }

    data class ShotMeta(
        val style: Style,
        val filter: PhotoFilter,
        val deviceName: String,
        /** Effective 35mm-equivalent focal length (already accounting for active zoom/lens). */
        val focal35mmFallback: Int?,
        /** Fallback aperture (e.g. 1.62f) when EXIF F-number is absent. */
        val apertureFallback: Float?,
        /** Optional processing badge such as "HDR", "HDR+", or "MFNR". */
        val modeTag: String? = null,
    )

    suspend fun apply(
        jpeg: ByteArray,
        meta: ShotMeta,
        scratchDir: File,
        exifSourceJpeg: ByteArray = jpeg,
        baseDescription: String? = null,
        alreadyUpright: Boolean = false,
    ): ByteArray {
        if (meta.style == Style.NONE) return jpeg
        val startMs = SystemClock.elapsedRealtime()

        val parsed = withContext(Dispatchers.IO) { readExifInfo(exifSourceJpeg, meta) }
        val framedJpeg = withContext(Dispatchers.Default) {
            val decoded = BitmapFactory.decodeByteArray(jpeg, 0, jpeg.size)
                ?: error("Gagal decode JPEG untuk watermark")
            val upright = if (alreadyUpright) decoded else rotateToUpright(decoded, parsed.orientation)
            if (upright !== decoded) decoded.recycle()

            val outBitmap = try {
                when (meta.style) {
                    Style.CLASSIC -> renderBottomBarFrame(upright, parsed, meta, dark = false)
                    Style.DARK -> renderBottomBarFrame(upright, parsed, meta, dark = true)
                    Style.FILM -> renderFilmPolaroidFrame(upright, parsed, meta)
                    Style.NONE -> upright
                }
            } finally {
                if (meta.style != Style.NONE) upright.recycle()
            }

            try {
                ByteArrayOutputStream(jpeg.size + 160 * 1024).use { baos ->
                    check(outBitmap.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, baos)) {
                        "Gagal encode JPEG watermark"
                    }
                    baos.toByteArray()
                }
            } finally {
                outBitmap.recycle()
            }
        }

        val wmDesc = "zeMaster Watermark (${meta.style.prefKey})"
        val desc = if (baseDescription.isNullOrBlank()) wmDesc else "$baseDescription · $wmDesc"
        val withExif = withContext(Dispatchers.IO) {
            ExifCopier.copy(
                fromJpeg = exifSourceJpeg,
                toJpeg = framedJpeg,
                scratchDir = scratchDir,
                description = desc,
                orientationOverride = ExifInterface.ORIENTATION_NORMAL,
            )
        }
        Log.d(TAG, "PhotoWatermark(${meta.style.name}) rendered in ${SystemClock.elapsedRealtime() - startMs} ms (${parsed.specsLine})")
        return withExif
    }

    private data class ExifInfo(
        val orientation: Int,
        val dateTimeText: String,
        val specsList: List<String>,
    ) {
        val specsLine: String get() = specsList.joinToString("  ")
        val specsDotted: String get() = specsList.joinToString("   ·   ")
    }

    private fun readExifInfo(exifJpeg: ByteArray, meta: ShotMeta): ExifInfo {
        val exif = runCatching { ExifInterface(ByteArrayInputStream(exifJpeg)) }.getOrNull()
        val orientation = exif?.getAttributeInt(
            ExifInterface.TAG_ORIENTATION,
            ExifInterface.ORIENTATION_NORMAL,
        ) ?: ExifInterface.ORIENTATION_NORMAL

        val rawDate = exif?.getAttribute(ExifInterface.TAG_DATETIME_ORIGINAL)
            ?: exif?.getAttribute(ExifInterface.TAG_DATETIME)
        val dateTimeText = formatDateTime(rawDate)

        val exifFocal35 = exif?.getAttributeInt(ExifInterface.TAG_FOCAL_LENGTH_IN_35MM_FILM, 0) ?: 0
        val focalMm = meta.focal35mmFallback?.takeIf { it > 0 } ?: exifFocal35.takeIf { it > 0 }

        val exifFNumber = exif?.getAttributeDouble(ExifInterface.TAG_F_NUMBER, 0.0)
            ?.takeIf { it > 0.0 }
            ?: meta.apertureFallback?.toDouble()?.takeIf { it > 0.0 }

        val exifExposure = exif?.getAttributeDouble(ExifInterface.TAG_EXPOSURE_TIME, 0.0)
            ?.takeIf { it > 0.0 }

        val exifIso = exif?.getAttributeInt(ExifInterface.TAG_PHOTOGRAPHIC_SENSITIVITY, 0)
            ?.takeIf { it > 0 }
            ?: @Suppress("DEPRECATION") exif?.getAttributeInt(ExifInterface.TAG_ISO_SPEED_RATINGS, 0)
                ?.takeIf { it > 0 }

        val parts = ArrayList<String>(4)
        focalMm?.let { parts += "${it}mm" }
        exifFNumber?.let { parts += formatAperture(it) }
        exifExposure?.let { parts += formatShutter(it) }
        exifIso?.let { parts += "ISO$it" }

        return ExifInfo(
            orientation = orientation,
            dateTimeText = dateTimeText,
            specsList = parts,
        )
    }

    /**
     * Style 1 ([Style.CLASSIC]) & Style 2 ([Style.DARK]):
     * Crisp 2-column flagship smartphone bottom bar (pure white for Classic; matte charcoal with
     * sleek subtle top/side bezel for Dark).
     */
    private fun renderBottomBarFrame(
        photo: Bitmap,
        info: ExifInfo,
        meta: ShotMeta,
        dark: Boolean,
    ): Bitmap {
        val w = photo.width
        val h = photo.height
        val shortSide = min(w, h).toFloat()
        val bezel = if (dark) (shortSide * 0.018f).roundToInt().coerceAtLeast(16) else 0
        val barH = (shortSide * 0.118f).roundToInt().coerceAtLeast(110)

        val outW = w + bezel * 2
        val outH = h + bezel + barH
        val out = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)

        val bgColor = if (dark) 0xFF111113.toInt() else Color.WHITE
        val primaryText = if (dark) 0xFFF4F4F6.toInt() else 0xFF141414.toInt()
        val lookTextColor = if (dark) 0xFFD8D8DE.toInt() else 0xFF2B2B2B.toInt()
        val dividerColor = if (dark) 0xFF3E3E44.toInt() else 0xFFCCCCCC.toInt()
        val subTextColor = if (dark) 0xFF94949C.toInt() else 0xFF7D7D7D.toInt()
        val hairlineColor = if (dark) 0xFF26262B.toInt() else 0xFFE6E6E6.toInt()

        canvas.drawColor(bgColor)
        canvas.drawBitmap(photo, bezel.toFloat(), bezel.toFloat(), null)

        val sepPaint = Paint().apply {
            color = hairlineColor
            style = Paint.Style.STROKE
            strokeWidth = (shortSide * 0.0008f).coerceAtLeast(1f)
        }
        if (dark) {
            canvas.drawRect(
                bezel.toFloat(),
                bezel.toFloat(),
                (bezel + w).toFloat(),
                (bezel + h).toFloat(),
                sepPaint,
            )
        } else {
            canvas.drawLine(0f, h.toFloat(), outW.toFloat(), h.toFloat(), sepPaint)
        }

        val padX = if (dark) maxOf(bezel.toFloat(), outW * 0.042f) else outW * 0.042f
        val barTop = (bezel + h).toFloat()
        val barCenterY = barTop + barH * 0.5f

        val titleSize = barH * 0.255f
        val subSize = barH * 0.168f

        val brandBoldPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = primaryText
            typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
            letterSpacing = 0.01f
        }
        val dividerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = dividerColor
            typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.NORMAL)
        }
        val lookPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = lookTextColor
            typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.NORMAL)
            letterSpacing = 0.015f
        }
        val subLeftPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = subTextColor
            typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.NORMAL)
            letterSpacing = 0.04f
        }
        val specPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = primaryText
            typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
            textAlign = Paint.Align.RIGHT
            letterSpacing = 0.015f
        }
        val subRightPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = subTextColor
            typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.NORMAL)
            textAlign = Paint.Align.RIGHT
            letterSpacing = 0.03f
        }

        val brandName = "zeMaster"
        val lookLabel = lookDisplayLabel(meta.filter)
        val rightSubText = buildRightSubtitle(meta)

        val logoBoxSize = barH * 0.44f
        val logoGap = barH * 0.18f
        val availTextW = outW - padX * 2f - logoBoxSize - logoGap
        val minGapBetweenCols = barH * 0.25f

        fun applySizes(scale: Float) {
            brandBoldPaint.textSize = titleSize * scale
            dividerPaint.textSize = titleSize * scale * 0.92f
            lookPaint.textSize = titleSize * scale * 0.88f
            subLeftPaint.textSize = subSize * scale
            specPaint.textSize = titleSize * scale * 0.90f
            subRightPaint.textSize = subSize * scale
        }

        var scale = 1f
        applySizes(scale)
        val pipeGap = titleSize * 0.28f
        val dotRadiusBase = titleSize * 0.14f

        fun measureLeftTop(s: Float): Float {
            val base = brandBoldPaint.measureText(brandName)
            if (lookLabel.isEmpty()) return base
            val pipeW = dividerPaint.measureText("|")
            val dotW = dotRadiusBase * s * 2f + pipeGap * s * 0.55f
            return base + pipeGap * s * 2f + pipeW + dotW + lookPaint.measureText(lookLabel)
        }

        val neededTop = measureLeftTop(1f) + specPaint.measureText(info.specsLine) + minGapBetweenCols
        val neededBot = subLeftPaint.measureText(info.dateTimeText) + subRightPaint.measureText(rightSubText) + minGapBetweenCols
        val maxNeeded = maxOf(neededTop, neededBot)
        if (maxNeeded > availTextW && availTextW > 0f) {
            scale = (availTextW / maxNeeded).coerceIn(0.60f, 1f)
            applySizes(scale)
        }

        val logoLeft = padX
        val logoTop = barCenterY - logoBoxSize * 0.5f
        drawZeMasterBadge(canvas, logoLeft, logoTop, logoBoxSize)

        val textStartX = logoLeft + logoBoxSize + logoGap
        val rightEdgeX = outW - padX
        val topBaseline = barCenterY - barH * 0.055f
        val botBaseline = barCenterY + barH * 0.235f

        var curX = textStartX
        canvas.drawText(brandName, curX, topBaseline, brandBoldPaint)
        curX += brandBoldPaint.measureText(brandName)

        if (lookLabel.isNotEmpty()) {
            curX += pipeGap * scale
            canvas.drawText("|", curX, topBaseline - titleSize * scale * 0.04f, dividerPaint)
            curX += dividerPaint.measureText("|") + pipeGap * scale

            val dotR = dotRadiusBase * scale
            val dotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = packAccentColor(meta.filter) }
            val dotCy = topBaseline - titleSize * scale * 0.30f
            canvas.drawCircle(curX + dotR, dotCy, dotR, dotPaint)
            curX += dotR * 2f + pipeGap * scale * 0.55f

            canvas.drawText(lookLabel, curX, topBaseline, lookPaint)
        }

        canvas.drawText(info.dateTimeText, textStartX, botBaseline, subLeftPaint)
        if (info.specsLine.isNotEmpty()) {
            canvas.drawText(info.specsLine, rightEdgeX, topBaseline, specPaint)
        }
        canvas.drawText(rightSubText, rightEdgeX, botBaseline, subRightPaint)

        return out
    }

    /**
     * Style 3 ([Style.FILM]):
     * Trending Instagram / Fujifilm / Leica LUX warm-paper 4-side Polaroid art border with
     * centered editorial typography in the bottom gallery chin.
     */
    private fun renderFilmPolaroidFrame(
        photo: Bitmap,
        info: ExifInfo,
        meta: ShotMeta,
    ): Bitmap {
        val w = photo.width
        val h = photo.height
        val shortSide = min(w, h).toFloat()
        val sidePad = (shortSide * 0.036f).roundToInt().coerceAtLeast(24)
        val chinH = (shortSide * 0.148f).roundToInt().coerceAtLeast(136)

        val outW = w + sidePad * 2
        val outH = h + sidePad + chinH
        val out = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)

        // Warm archival fine-art photo paper background.
        canvas.drawColor(0xFFFAF8F4.toInt())
        canvas.drawBitmap(photo, sidePad.toFloat(), sidePad.toFloat(), null)

        // Delicate recessed border around the image.
        val borderPaint = Paint().apply {
            color = 0xFFE4E0D8.toInt()
            style = Paint.Style.STROKE
            strokeWidth = (shortSide * 0.0009f).coerceAtLeast(1f)
        }
        canvas.drawRect(
            sidePad.toFloat(),
            sidePad.toFloat(),
            (sidePad + w).toFloat(),
            (sidePad + h).toFloat(),
            borderPaint,
        )

        val cx = outW * 0.5f
        val chinTop = (sidePad + h).toFloat()
        val maxContentW = outW - sidePad * 2.4f

        val titleSize = chinH * 0.205f
        val specSize = chinH * 0.145f
        val metaSize = chinH * 0.120f

        val brandPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = 0xFF181818.toInt()
            typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
            letterSpacing = 0.03f
        }
        val sepPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = 0xFFBFBBB2.toInt()
            typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.NORMAL)
        }
        val lookPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = 0xFF3A3936.toInt()
            typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.NORMAL)
            letterSpacing = 0.04f
        }
        val specPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = 0xFF2E2D2B.toInt()
            typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
            textAlign = Paint.Align.CENTER
            letterSpacing = 0.08f
        }
        val metaPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = 0xFF8C887F.toInt()
            typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.NORMAL)
            textAlign = Paint.Align.CENTER
            letterSpacing = 0.06f
        }

        val brandName = "zeMaster"
        val lookLabel = lookDisplayLabel(meta.filter)
        val specsCentered = info.specsDotted
        val bottomLine = "${info.dateTimeText}   ·   ${buildRightSubtitle(meta)}"

        val badgeSizeBase = titleSize * 1.15f
        val gapBase = titleSize * 0.34f
        val dotRBase = titleSize * 0.14f

        fun applyScale(s: Float) {
            brandPaint.textSize = titleSize * s
            sepPaint.textSize = titleSize * s * 0.92f
            lookPaint.textSize = titleSize * s * 0.86f
            specPaint.textSize = specSize * s
            metaPaint.textSize = metaSize * s
        }

        applyScale(1f)
        fun row1Width(s: Float): Float {
            val badgeW = badgeSizeBase * s + gapBase * s * 0.8f
            val brandW = brandPaint.measureText(brandName)
            if (lookLabel.isEmpty()) return badgeW + brandW
            val sepW = sepPaint.measureText("|") + gapBase * s * 1.8f
            val dotW = dotRBase * s * 2f + gapBase * s * 0.6f
            return badgeW + brandW + sepW + dotW + lookPaint.measureText(lookLabel)
        }

        val widest = maxOf(
            row1Width(1f),
            specPaint.measureText(specsCentered),
            metaPaint.measureText(bottomLine),
        )
        val scale = if (widest > maxContentW && maxContentW > 0f) {
            (maxContentW / widest).coerceIn(0.62f, 1f)
        } else {
            1f
        }
        applyScale(scale)

        val row1Y = chinTop + chinH * 0.35f
        val row2Y = chinTop + chinH * 0.61f
        val row3Y = chinTop + chinH * 0.81f

        // Row 1 centered: [zeMaster badge] zeMaster | [dot] Fuji Classic Chrome
        val totalR1 = row1Width(scale)
        var x = cx - totalR1 * 0.5f
        val badgeSize = badgeSizeBase * scale
        drawZeMasterBadge(canvas, x, row1Y - badgeSize * 0.78f, badgeSize)
        x += badgeSize + gapBase * scale * 0.8f

        canvas.drawText(brandName, x, row1Y, brandPaint)
        x += brandPaint.measureText(brandName)

        if (lookLabel.isNotEmpty()) {
            x += gapBase * scale * 0.9f
            canvas.drawText("|", x, row1Y - titleSize * scale * 0.04f, sepPaint)
            x += sepPaint.measureText("|") + gapBase * scale * 0.9f

            val dotR = dotRBase * scale
            val dotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = packAccentColor(meta.filter) }
            canvas.drawCircle(x + dotR, row1Y - titleSize * scale * 0.28f, dotR, dotPaint)
            x += dotR * 2f + gapBase * scale * 0.6f

            canvas.drawText(lookLabel, x, row1Y, lookPaint)
        }

        // Row 2 centered: 23mm · f/1.6 · 1/250s · ISO100
        if (specsCentered.isNotEmpty()) {
            canvas.drawText(specsCentered, cx, row2Y, specPaint)
        }

        // Row 3 centered: 2026.12.07 12:51 · Xiaomi 15T Pro
        canvas.drawText(bottomLine, cx, row3Y, metaPaint)

        return out
    }

    private fun buildRightSubtitle(meta: ShotMeta): String = buildString {
        append(meta.deviceName)
        if (!meta.modeTag.isNullOrBlank()) {
            append("  ·  ")
            append(meta.modeTag)
        }
    }

    /**
     * Draws the crisp vector zeMaster badge (matching Icon Logo.png / ic_launcher_foreground.xml)
     * natively onto [canvas] at any print resolution.
     */
    private fun drawZeMasterBadge(canvas: Canvas, left: Float, top: Float, size: Float) {
        val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xFFFFC107.toInt() }
        val corner = size * 0.22f
        canvas.drawRoundRect(RectF(left, top, left + size, top + size), corner, corner, bgPaint)

        val innerScale = (size * 0.64f) / 135f
        val markW = 135f * innerScale
        val markH = 104f * innerScale
        val ox = left + (size - markW) * 0.5f
        val oy = top + (size - markH) * 0.5f

        val markPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = 0xFF111111.toInt()
            style = Paint.Style.FILL
        }

        val p1 = Path().apply {
            moveTo(ox + 4f * innerScale, oy + 0f * innerScale)
            lineTo(ox + 96f * innerScale, oy + 0f * innerScale)
            lineTo(ox + 135f * innerScale, oy + 39f * innerScale)
            lineTo(ox + 135f * innerScale, oy + 100f * innerScale)
            lineTo(ox + 76f * innerScale, oy + 40f * innerScale)
            lineTo(ox + 44f * innerScale, oy + 40f * innerScale)
            close()
        }
        val p2 = Path().apply {
            moveTo(ox + 0f * innerScale, oy + 4f * innerScale)
            lineTo(ox + 59f * innerScale, oy + 64f * innerScale)
            lineTo(ox + 91f * innerScale, oy + 64f * innerScale)
            lineTo(ox + 131f * innerScale, oy + 104f * innerScale)
            lineTo(ox + 39f * innerScale, oy + 104f * innerScale)
            lineTo(ox + 0f * innerScale, oy + 65f * innerScale)
            close()
        }
        canvas.drawPath(p1, markPaint)
        canvas.drawPath(p2, markPaint)
    }

    private fun lookDisplayLabel(filter: PhotoFilter): String = when (filter.pack) {
        PhotoFilter.Pack.FUJI -> filter.description
        PhotoFilter.Pack.LEICA -> filter.description
        PhotoFilter.Pack.CUSTOM -> filter.description
        null -> "Pro Camera"
    }

    private fun packAccentColor(filter: PhotoFilter): Int = when (filter.pack) {
        PhotoFilter.Pack.LEICA -> 0xFFE20613.toInt()
        PhotoFilter.Pack.FUJI -> 0xFF009B54.toInt()
        PhotoFilter.Pack.CUSTOM -> 0xFFFFB300.toInt()
        null -> 0xFF9E9E9E.toInt()
    }

    private fun formatDateTime(exifDate: String?): String {
        if (!exifDate.isNullOrBlank()) {
            val parts = exifDate.trim().split(' ')
            if (parts.size >= 2) {
                val datePart = parts[0].replace(':', '.')
                val timePart = parts[1].take(5)
                if (datePart.length == 10 && timePart.length == 5) {
                    return "$datePart  $timePart"
                }
            }
        }
        return SimpleDateFormat("yyyy.MM.dd  HH:mm", Locale.US).format(Date())
    }

    private fun formatAperture(fNumber: Double): String {
        val rounded1 = (fNumber * 10.0).roundToInt() / 10.0
        return if (rounded1 == rounded1.toInt().toDouble()) {
            "f/${rounded1.toInt()}"
        } else {
            String.format(Locale.US, "f/%.1f", fNumber)
        }
    }

    private fun formatShutter(seconds: Double): String = when {
        seconds < 0.45 -> "1/${(1.0 / seconds).roundToInt().coerceAtLeast(1)}s"
        seconds < 10.0 -> {
            val s = String.format(Locale.US, "%.1f", seconds).removeSuffix(".0")
            "${s}s"
        }
        else -> "${seconds.roundToInt()}s"
    }

    private fun rotateToUpright(bitmap: Bitmap, orientation: Int): Bitmap {
        val matrix = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.setScale(-1f, 1f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.setRotate(180f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> {
                matrix.setRotate(180f)
                matrix.postScale(-1f, 1f)
            }
            ExifInterface.ORIENTATION_TRANSPOSE -> {
                matrix.setRotate(90f)
                matrix.postScale(-1f, 1f)
            }
            ExifInterface.ORIENTATION_ROTATE_90 -> matrix.setRotate(90f)
            ExifInterface.ORIENTATION_TRANSVERSE -> {
                matrix.setRotate(-90f)
                matrix.postScale(-1f, 1f)
            }
            ExifInterface.ORIENTATION_ROTATE_270 -> matrix.setRotate(-90f)
            else -> return bitmap
        }
        return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
    }
}
