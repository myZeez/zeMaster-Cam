package com.zeez.zecam.hdr

import androidx.exifinterface.media.ExifInterface
import java.io.ByteArrayInputStream
import java.io.File

/** Carries the camera's EXIF (device, exposure, timestamps) over to a JPEG re-encoded by OpenCV. */
object ExifCopier {

    private val TAGS = listOf(
        ExifInterface.TAG_MAKE,
        ExifInterface.TAG_MODEL,
        ExifInterface.TAG_ORIENTATION,
        ExifInterface.TAG_DATETIME,
        ExifInterface.TAG_DATETIME_ORIGINAL,
        ExifInterface.TAG_DATETIME_DIGITIZED,
        ExifInterface.TAG_SUBSEC_TIME,
        ExifInterface.TAG_SUBSEC_TIME_ORIGINAL,
        ExifInterface.TAG_SUBSEC_TIME_DIGITIZED,
        ExifInterface.TAG_OFFSET_TIME,
        ExifInterface.TAG_OFFSET_TIME_ORIGINAL,
        ExifInterface.TAG_OFFSET_TIME_DIGITIZED,
        ExifInterface.TAG_EXPOSURE_TIME,
        ExifInterface.TAG_F_NUMBER,
        ExifInterface.TAG_APERTURE_VALUE,
        ExifInterface.TAG_PHOTOGRAPHIC_SENSITIVITY,
        ExifInterface.TAG_FOCAL_LENGTH,
        ExifInterface.TAG_FOCAL_LENGTH_IN_35MM_FILM,
        ExifInterface.TAG_WHITE_BALANCE,
        ExifInterface.TAG_FLASH,
        ExifInterface.TAG_LENS_MAKE,
        ExifInterface.TAG_LENS_MODEL,
    )

    fun copy(
        fromJpeg: ByteArray,
        toJpeg: ByteArray,
        scratchDir: File,
        description: String,
        orientationOverride: Int? = null,
    ): ByteArray {
        val source = ExifInterface(ByteArrayInputStream(fromJpeg))
        // ExifInterface can only rewrite a seekable file, not an in-memory buffer.
        val tmp = File.createTempFile("hdr_exif", ".jpg", scratchDir)
        try {
            tmp.writeBytes(toJpeg)
            val target = ExifInterface(tmp)
            TAGS.forEach { tag -> source.getAttribute(tag)?.let { target.setAttribute(tag, it) } }
            orientationOverride?.let { target.setAttribute(ExifInterface.TAG_ORIENTATION, it.toString()) }
            target.setAttribute(ExifInterface.TAG_SOFTWARE, "zeMaster")
            target.setAttribute(ExifInterface.TAG_IMAGE_DESCRIPTION, description)
            target.saveAttributes()
            return tmp.readBytes()
        } finally {
            tmp.delete()
        }
    }
}
