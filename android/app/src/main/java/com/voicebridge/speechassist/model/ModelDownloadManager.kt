package com.voicebridge.speechassist.model

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL

class ModelDownloadManager {

    suspend fun downloadModel(
        url: String,
        destinationFile: File,
        onProgress: (percent: Int, downloadedBytes: Long, totalBytes: Long) -> Unit,
    ): Result<File> = withContext(Dispatchers.IO) {
        runCatching {
            require(url.startsWith("http://") || url.startsWith("https://")) {
                "Model URL must be http/https."
            }

            destinationFile.parentFile?.mkdirs()
            val tempFile = File(destinationFile.parentFile, "${destinationFile.name}.part")
            if (tempFile.exists()) tempFile.delete()

            val connection = (URL(url).openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = 30_000
                readTimeout = 30_000
                doInput = true
            }
            connection.connect()

            val code = connection.responseCode
            if (code !in 200..299) {
                connection.disconnect()
                error("Download failed with HTTP $code")
            }

            val totalBytes = connection.contentLengthLong
            var downloaded = 0L
            var lastPercent = -1
            val buffer = ByteArray(DEFAULT_BUFFER_SIZE)

            connection.inputStream.use { input ->
                FileOutputStream(tempFile).use { output ->
                    while (true) {
                        val read = input.read(buffer)
                        if (read <= 0) break
                        output.write(buffer, 0, read)
                        downloaded += read

                        if (totalBytes > 0) {
                            val percent = ((downloaded * 100) / totalBytes).toInt().coerceIn(0, 100)
                            if (percent != lastPercent) {
                                lastPercent = percent
                                onProgress(percent, downloaded, totalBytes)
                            }
                        } else {
                            onProgress(0, downloaded, totalBytes)
                        }
                    }
                    output.flush()
                }
            }
            connection.disconnect()

            if (destinationFile.exists()) destinationFile.delete()
            if (!tempFile.renameTo(destinationFile)) {
                tempFile.copyTo(destinationFile, overwrite = true)
                tempFile.delete()
            }

            onProgress(100, destinationFile.length(), destinationFile.length())
            destinationFile
        }.onFailure {
            val partial = File(destinationFile.parentFile, "${destinationFile.name}.part")
            if (partial.exists()) partial.delete()
        }
    }
}
