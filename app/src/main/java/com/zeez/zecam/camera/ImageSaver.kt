package com.zeez.zecam.camera

import android.content.ContentValues
import android.content.Context
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.DngCreator
import android.hardware.camera2.CaptureResult
import android.media.Image
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import androidx.exifinterface.media.ExifInterface
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.withContext
import java.io.File
import java.io.OutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors

/** Writes captured images to the shared gallery, off the camera thread. */
class ImageSaver(private val context: Context) {

    private val ioDispatcher =
        Executors.newSingleThreadExecutor { Thread(it, "ImageSaverExecutor") }
            .asCoroutineDispatcher()

    suspend fun saveJpeg(bytes: ByteArray, baseName: String): Uri =
        save("$baseName.jpg", "image/jpeg") { it.write(bytes) }

    /** Writes [rawImage] as a DNG and always closes it, even on failure. */
    suspend fun saveDng(
        rawImage: Image,
        result: CaptureResult,
        characteristics: CameraCharacteristics,
        orientationDegrees: Int,
        baseName: String,
    ): Uri = try {
        save("$baseName.dng", "image/x-adobe-dng") { out ->
            val dng = DngCreator(characteristics, result)
            try {
                dng.setOrientation(exifOrientation(orientationDegrees))
                dng.writeImage(out, rawImage)
            } finally {
                dng.close()
            }
        }
    } finally {
        rawImage.close()
    }

    private suspend fun save(
        fileName: String,
        mimeType: String,
        write: (OutputStream) -> Unit,
    ): Uri = withContext(ioDispatcher) {
        val resolver = context.contentResolver
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, fileName)
            put(MediaStore.Images.Media.MIME_TYPE, mimeType)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/$ALBUM")
                put(MediaStore.Images.Media.IS_PENDING, 1)
            } else {
                val dir = File(
                    Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES), ALBUM
                ).apply { mkdirs() }
                @Suppress("DEPRECATION")
                put(MediaStore.Images.Media.DATA, File(dir, fileName).absolutePath)
            }
        }

        val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            ?: error("MediaStore insert gagal")
        try {
            resolver.openOutputStream(uri)!!.use(write)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                resolver.update(
                    uri,
                    ContentValues().apply { put(MediaStore.Images.Media.IS_PENDING, 0) },
                    null, null,
                )
            }
        } catch (e: Exception) {
            resolver.delete(uri, null, null)
            throw e
        }
        uri
    }

    fun release() = ioDispatcher.close()

    companion object {
        const val ALBUM = "zeMaster"

        /** Shared base name so a JPEG and its DNG sort side by side in the gallery. */
        fun newBaseName(): String =
            "ZEM_" + SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).format(Date())

        private fun exifOrientation(degrees: Int) = when (degrees) {
            90 -> ExifInterface.ORIENTATION_ROTATE_90
            180 -> ExifInterface.ORIENTATION_ROTATE_180
            270 -> ExifInterface.ORIENTATION_ROTATE_270
            else -> ExifInterface.ORIENTATION_NORMAL
        }
    }
}
