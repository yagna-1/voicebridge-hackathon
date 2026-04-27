package com.voicebridge.speechassist.inference

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import androidx.core.content.ContextCompat
import kotlin.math.sqrt

class AudioCapture(private val context: Context) {

    private val sampleRate = 16000
    private val channelConfig = AudioFormat.CHANNEL_IN_MONO
    private val audioFormat = AudioFormat.ENCODING_PCM_16BIT
    private val minBufferSize = AudioRecord.getMinBufferSize(sampleRate, channelConfig, audioFormat)
    private val bufferSize = if (minBufferSize > 0) minBufferSize * 2 else sampleRate

    private var audioRecord: AudioRecord? = null
    var isRecording: Boolean = false
        private set

    fun hasPermission(): Boolean {
        return ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED
    }

    fun recordWithVAD(
        silenceThreshold: Float = 0.015f,
        silenceDurationMs: Int = 1200,
        maxDurationMs: Int = 8000,
    ): FloatArray {
        if (!hasPermission()) throw SecurityException("RECORD_AUDIO permission required.")

        val maxSamples = sampleRate * maxDurationMs / 1000
        val silenceSamplesThreshold = sampleRate * silenceDurationMs / 1000
        val shortBuffer = ShortArray(bufferSize / 2)
        val allSamples = ArrayList<Float>(maxSamples)

        var silenceSamples = 0
        var hasSpeechStarted = false

        audioRecord = AudioRecord(
            MediaRecorder.AudioSource.MIC,
            sampleRate,
            channelConfig,
            audioFormat,
            bufferSize,
        )

        val recorder = audioRecord ?: return floatArrayOf()
        if (recorder.state != AudioRecord.STATE_INITIALIZED) {
            stopRecording()
            return floatArrayOf()
        }

        recorder.startRecording()
        isRecording = true

        while (isRecording && allSamples.size < maxSamples) {
            val read = recorder.read(shortBuffer, 0, shortBuffer.size)
            if (read <= 0) continue

            var energy = 0.0
            for (i in 0 until read) {
                val sample = shortBuffer[i] / 32768f
                allSamples.add(sample)
                energy += sample * sample
            }

            val rms = sqrt(energy / read).toFloat()
            if (rms > silenceThreshold) {
                hasSpeechStarted = true
                silenceSamples = 0
            } else if (hasSpeechStarted) {
                silenceSamples += read
                if (silenceSamples >= silenceSamplesThreshold) break
            }
        }

        stopRecording()
        if (!hasSpeechStarted) return floatArrayOf()

        val trimCount = silenceSamples.coerceAtMost(allSamples.size)
        val trimmedSize = (allSamples.size - trimCount).coerceAtLeast(0)
        return allSamples.subList(0, trimmedSize).toFloatArray()
    }

    fun stopRecording() {
        isRecording = false
        val recorder = audioRecord
        audioRecord = null
        recorder?.let {
            runCatching { it.stop() }
            runCatching { it.release() }
        }
    }
}
