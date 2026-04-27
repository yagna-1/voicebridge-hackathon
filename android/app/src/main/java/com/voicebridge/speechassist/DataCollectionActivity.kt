package com.voicebridge.speechassist

import android.Manifest
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Bundle
import android.widget.Button
import android.widget.ProgressBar
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.BufferedOutputStream
import java.io.DataOutputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

class DataCollectionActivity : AppCompatActivity() {

    private val sampleRate = 16000
    private val channelConfig = AudioFormat.CHANNEL_IN_MONO
    private val audioFormat = AudioFormat.ENCODING_PCM_16BIT
    private val minBuffer = AudioRecord.getMinBufferSize(sampleRate, channelConfig, audioFormat)
    private val bufferSize = if (minBuffer > 0) minBuffer * 2 else sampleRate

    private var audioRecord: AudioRecord? = null
    private var isRecording = false
    private var recordingJob: Job? = null

    private lateinit var prompts: List<PromptLine>
    private var currentIndex = 0

    private lateinit var tvSentence: TextView
    private lateinit var tvProgress: TextView
    private lateinit var tvSavePath: TextView
    private lateinit var btnRecord: Button
    private lateinit var btnNext: Button
    private lateinit var btnRetake: Button
    private lateinit var progressBar: ProgressBar

    data class PromptLine(
        val id: String,
        val text: String,
    )

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_data_collection)

        tvSentence = findViewById(R.id.tvSentence)
        tvProgress = findViewById(R.id.tvProgress)
        tvSavePath = findViewById(R.id.tvSavePath)
        btnRecord = findViewById(R.id.btnRecord)
        btnNext = findViewById(R.id.btnNext)
        btnRetake = findViewById(R.id.btnRetake)
        progressBar = findViewById(R.id.progressBar)

        prompts = loadPrompts()
        updateUiForCurrentPrompt()
        requestAudioPermissionIfNeeded()
        bindActions()
    }

    override fun onDestroy() {
        stopRecording()
        super.onDestroy()
    }

    private fun bindActions() {
        btnRecord.setOnClickListener {
            if (isRecording) {
                stopRecording()
            } else {
                startRecording()
            }
        }

        btnNext.setOnClickListener {
            if (currentIndex < prompts.lastIndex) {
                currentIndex += 1
                updateUiForCurrentPrompt()
            }
        }

        btnRetake.setOnClickListener {
            deleteCurrentRecording()
            btnRecord.isEnabled = true
            btnRecord.text = "Start Recording"
        }
    }

    private fun updateUiForCurrentPrompt() {
        if (prompts.isEmpty()) {
            tvSentence.text = "No prompts found in assets/sentence_list.txt"
            tvProgress.text = "0 / 0"
            btnRecord.isEnabled = false
            btnNext.isEnabled = false
            btnRetake.isEnabled = false
            return
        }

        val prompt = prompts[currentIndex]
        tvSentence.text = prompt.text
        tvProgress.text = "${currentIndex + 1} / ${prompts.size}   (${prompt.id})"
        progressBar.max = prompts.size
        progressBar.progress = currentIndex + 1
        tvSavePath.text = "Saving to: ${recordingsDir().absolutePath}"
        btnRecord.text = "Start Recording"
        btnRecord.isEnabled = true
        btnNext.isEnabled = currentIndex < prompts.lastIndex
        btnRetake.isEnabled = true
    }

    private fun startRecording() {
        if (ActivityCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            requestAudioPermissionIfNeeded()
            return
        }

        val recorder = AudioRecord(
            MediaRecorder.AudioSource.MIC,
            sampleRate,
            channelConfig,
            audioFormat,
            bufferSize,
        )
        if (recorder.state != AudioRecord.STATE_INITIALIZED) {
            tvSavePath.text = "Audio recorder failed to initialize."
            recorder.release()
            return
        }

        audioRecord = recorder
        isRecording = true
        btnRecord.text = "Stop Recording"
        btnNext.isEnabled = false

        recordingJob = lifecycleScope.launch(Dispatchers.IO) {
            val audioSamples = mutableListOf<Short>()
            val temp = ShortArray(bufferSize / 2)

            try {
                recorder.startRecording()
                while (isRecording) {
                    val read = recorder.read(temp, 0, temp.size)
                    if (read <= 0) continue
                    for (i in 0 until read) {
                        audioSamples.add(temp[i])
                    }
                }

                if (audioSamples.isNotEmpty()) {
                    saveCurrentPromptRecording(audioSamples.toShortArray())
                }
            } finally {
                runCatching { recorder.stop() }
                runCatching { recorder.release() }
                withContext(Dispatchers.Main) {
                    audioRecord = null
                    recordingJob = null
                }
            }
        }
    }

    private fun stopRecording() {
        if (!isRecording) return
        isRecording = false
        btnRecord.text = "Recorded"
        btnRecord.isEnabled = false
        btnNext.isEnabled = currentIndex < prompts.lastIndex
    }

    private suspend fun saveCurrentPromptRecording(audioData: ShortArray) {
        val prompt = prompts[currentIndex]
        val outDir = recordingsDir()
        outDir.mkdirs()

        val wavFile = File(outDir, "sentence_${prompt.id}.wav")
        val txtFile = File(outDir, "sentence_${prompt.id}.txt")
        writeWavFile(wavFile, audioData)
        txtFile.writeText(prompt.text, Charsets.UTF_8)

        withContext(Dispatchers.Main) {
            tvSavePath.text = "Saved: ${wavFile.name} and ${txtFile.name}"
        }
    }

    private fun writeWavFile(file: File, audioData: ShortArray) {
        val numChannels = 1
        val bitsPerSample = 16
        val byteRate = sampleRate * numChannels * bitsPerSample / 8
        val blockAlign = numChannels * bitsPerSample / 8
        val dataSize = audioData.size * 2

        FileOutputStream(file).use { fos ->
            DataOutputStream(BufferedOutputStream(fos)).use { dos ->
                dos.writeBytes("RIFF")
                dos.writeInt(Integer.reverseBytes(36 + dataSize))
                dos.writeBytes("WAVE")
                dos.writeBytes("fmt ")
                dos.writeInt(Integer.reverseBytes(16))
                dos.writeShort(java.lang.Short.reverseBytes(1).toInt())
                dos.writeShort(java.lang.Short.reverseBytes(numChannels.toShort()).toInt())
                dos.writeInt(Integer.reverseBytes(sampleRate))
                dos.writeInt(Integer.reverseBytes(byteRate))
                dos.writeShort(java.lang.Short.reverseBytes(blockAlign.toShort()).toInt())
                dos.writeShort(java.lang.Short.reverseBytes(bitsPerSample.toShort()).toInt())
                dos.writeBytes("data")
                dos.writeInt(Integer.reverseBytes(dataSize))

                val buffer = ByteBuffer.allocate(dataSize).order(ByteOrder.LITTLE_ENDIAN)
                for (sample in audioData) buffer.putShort(sample)
                dos.write(buffer.array())
            }
        }
    }

    private fun deleteCurrentRecording() {
        val prompt = prompts.getOrNull(currentIndex) ?: return
        val outDir = recordingsDir()
        File(outDir, "sentence_${prompt.id}.wav").delete()
        File(outDir, "sentence_${prompt.id}.txt").delete()
        tvSavePath.text = "Deleted recordings for sentence ${prompt.id}."
    }

    private fun recordingsDir(): File = File(getExternalFilesDir(null), "speech_recordings")

    private fun loadPrompts(): List<PromptLine> {
        val lines = assets.open("sentence_list.txt").bufferedReader().use { it.readLines() }
        return lines.mapNotNull { line ->
            val cleaned = line.trim()
            if (cleaned.isEmpty()) return@mapNotNull null
            val parts = cleaned.split('\t', limit = 2)
            if (parts.size < 2) return@mapNotNull null
            PromptLine(id = parts[0].trim(), text = parts[1].trim())
        }
    }

    private fun requestAudioPermissionIfNeeded() {
        if (ActivityCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED
        ) return
        ActivityCompat.requestPermissions(
            this,
            arrayOf(Manifest.permission.RECORD_AUDIO),
            1001,
        )
    }
}
