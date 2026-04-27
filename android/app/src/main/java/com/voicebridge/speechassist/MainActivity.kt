package com.voicebridge.speechassist

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.ProgressBar
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import com.voicebridge.speechassist.actions.ActionDispatcher
import com.voicebridge.speechassist.actions.ActionResult
import com.voicebridge.speechassist.inference.AudioCapture
import com.voicebridge.speechassist.inference.GemmaInferenceEngine
import com.voicebridge.speechassist.model.ModelDownloadConfig
import com.voicebridge.speechassist.model.ModelDownloadManager
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Locale

class MainActivity : AppCompatActivity() {

    private lateinit var btnRecord: Button
    private lateinit var btnOpenDataCollection: Button
    private lateinit var btnDownloadModel: Button
    private lateinit var btnRunDemoCommand: Button
    private lateinit var etDemoCommand: EditText
    private lateinit var tvStatus: TextView
    private lateinit var tvTranscription: TextView
    private lateinit var tvAction: TextView
    private lateinit var tvModelStatus: TextView
    private lateinit var tvDownloadStatus: TextView
    private lateinit var progressBar: ProgressBar
    private lateinit var progressDownloadModel: ProgressBar

    private lateinit var gemmaEngine: GemmaInferenceEngine
    private lateinit var audioCapture: AudioCapture
    private lateinit var actionDispatcher: ActionDispatcher
    private val modelDownloadManager = ModelDownloadManager()

    private var isBusy = false
    private var isDownloadingModel = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        bindViews()
        initComponents()
        setupListeners()
        ensurePermissions()
    }

    override fun onDestroy() {
        gemmaEngine.release()
        audioCapture.stopRecording()
        super.onDestroy()
    }

    private fun bindViews() {
        btnRecord = findViewById(R.id.btnRecord)
        btnOpenDataCollection = findViewById(R.id.btnOpenDataCollection)
        btnDownloadModel = findViewById(R.id.btnDownloadModel)
        btnRunDemoCommand = findViewById(R.id.btnRunDemoCommand)
        etDemoCommand = findViewById(R.id.etDemoCommand)
        tvStatus = findViewById(R.id.tvStatus)
        tvTranscription = findViewById(R.id.tvTranscription)
        tvAction = findViewById(R.id.tvAction)
        tvModelStatus = findViewById(R.id.tvModelStatus)
        tvDownloadStatus = findViewById(R.id.tvDownloadStatus)
        progressBar = findViewById(R.id.progressBar)
        progressDownloadModel = findViewById(R.id.progressDownloadModel)
    }

    private fun initComponents() {
        gemmaEngine = GemmaInferenceEngine(this)
        audioCapture = AudioCapture(this)
        actionDispatcher = ActionDispatcher(this)
        etDemoCommand.setText("call my doctor")

        isBusy = true
        setLoadingState("Initializing model...")
        lifecycleScope.launch {
            try {
                gemmaEngine.initialize()
                refreshModelStateMessage()
            } catch (e: Exception) {
                setReadyState(
                    modelMessage = "Model initialization failed.",
                    statusMessage = "Error: ${e.message}",
                )
            } finally {
                isBusy = false
                updateInteractiveControls()
            }
        }
    }

    private fun setupListeners() {
        btnOpenDataCollection.setOnClickListener {
            startActivity(Intent(this, DataCollectionActivity::class.java))
        }

        btnRecord.setOnClickListener {
            if (!isBusy) startListeningAndDispatch()
        }

        btnDownloadModel.setOnClickListener {
            if (!isDownloadingModel) startModelDownload()
        }

        btnRunDemoCommand.setOnClickListener {
            if (!isBusy && !isDownloadingModel) {
                runDemoCommand()
            }
        }
    }

    private fun startListeningAndDispatch() {
        if (!audioCapture.hasPermission()) {
            ensurePermissions()
            setStatus("Microphone permission required.")
            return
        }

        isBusy = true
        setProcessingState("Listening...")
        tvTranscription.text = ""
        tvAction.text = ""

        lifecycleScope.launch {
            try {
                val audio = withContext(Dispatchers.IO) {
                    audioCapture.recordWithVAD(
                        silenceThreshold = 0.015f,
                        silenceDurationMs = 1200,
                        maxDurationMs = 8000,
                    )
                }
                if (audio.isEmpty()) {
                    setReadyState(
                        modelMessage = tvModelStatus.text.toString(),
                        statusMessage = "No speech detected. Try again.",
                    )
                    return@launch
                }

                setProcessingState("Transcribing...")
                val transcription = gemmaEngine.transcribe(audio)
                tvTranscription.text = if (transcription.isBlank()) {
                    "(No transcription returned. Check model audio support/runtime compatibility.)"
                } else {
                    transcription
                }

                if (transcription.isBlank()) {
                    setReadyState(
                        modelMessage = tvModelStatus.text.toString(),
                        statusMessage = "Captured audio. Use typed demo mode or verify audio-capable model export.",
                    )
                    return@launch
                }

                runCommandFlow(transcription)
                setReadyState(
                    modelMessage = tvModelStatus.text.toString(),
                    statusMessage = "Ready for next command.",
                )
            } catch (e: Exception) {
                setReadyState(
                    modelMessage = tvModelStatus.text.toString(),
                    statusMessage = "Error: ${e.message}",
                )
            } finally {
                isBusy = false
                updateInteractiveControls()
            }
        }
    }

    private fun runDemoCommand() {
        val command = etDemoCommand.text.toString().trim()
        if (command.isBlank()) {
            setStatus("Type a command first, for example: call my doctor")
            return
        }

        isBusy = true
        updateInteractiveControls()
        setProcessingState("Running demo command...")
        tvTranscription.text = command
        tvAction.text = ""

        lifecycleScope.launch {
            try {
                runCommandFlow(command)
                setReadyState(
                    modelMessage = tvModelStatus.text.toString(),
                    statusMessage = "Demo command complete.",
                )
            } catch (e: Exception) {
                setReadyState(
                    modelMessage = tvModelStatus.text.toString(),
                    statusMessage = "Demo error: ${e.message}",
                )
            } finally {
                isBusy = false
                updateInteractiveControls()
            }
        }
    }

    private suspend fun runCommandFlow(commandText: String) {
        setProcessingState("Understanding command...")
        val intent = gemmaEngine.parseIntent(commandText)
        val result = actionDispatcher.dispatch(intent)
        renderActionResult(result)
    }

    private fun renderActionResult(result: ActionResult) {
        when (result) {
            is ActionResult.Success -> {
                tvAction.setTextColor(ContextCompat.getColor(this@MainActivity, android.R.color.holo_green_dark))
                tvAction.text = result.message
            }

            is ActionResult.Failure -> {
                tvAction.setTextColor(ContextCompat.getColor(this@MainActivity, android.R.color.holo_red_dark))
                tvAction.text = result.error
            }

            ActionResult.ReadText -> {
                tvAction.setTextColor(ContextCompat.getColor(this@MainActivity, android.R.color.holo_blue_light))
                tvAction.text = "Read-text mode requested. Connect this to camera OCR flow."
            }
        }
    }

    private fun startModelDownload() {
        val url = ModelDownloadConfig.MODEL_URL
        if (url.contains("REPLACE_WITH_PUBLIC_MODEL_URL")) {
            setStatus("Set MODEL_URL in ModelDownloadConfig.kt before downloading.")
            return
        }

        val destination = gemmaEngine.expectedModelFile()
        if (destination.exists() && destination.length() > 0) {
            lifecycleScope.launch {
                gemmaEngine.reloadModelFromDisk()
                refreshModelStateMessage()
                setStatus("Model already present at ${destination.absolutePath}")
            }
            return
        }

        isDownloadingModel = true
        updateInteractiveControls()
        progressDownloadModel.visibility = View.VISIBLE
        tvDownloadStatus.visibility = View.VISIBLE
        progressDownloadModel.progress = 0
        tvDownloadStatus.text = "Starting model download..."

        lifecycleScope.launch {
            val result = modelDownloadManager.downloadModel(
                url = url,
                destinationFile = destination,
            ) { percent, downloadedBytes, totalBytes ->
                runOnUiThread {
                    progressDownloadModel.progress = percent
                    tvDownloadStatus.text = buildString {
                        append("Downloading: ")
                        append(percent)
                        append("%  (")
                        append(formatBytes(downloadedBytes))
                        if (totalBytes > 0) {
                            append(" / ")
                            append(formatBytes(totalBytes))
                        }
                        append(")")
                    }
                }
            }

            if (result.isSuccess) {
                val file = result.getOrThrow()
                gemmaEngine.reloadModelFromDisk()
                refreshModelStateMessage()
                tvDownloadStatus.text = "Download complete: ${file.name} (${formatBytes(file.length())})"
            } else {
                val error = result.exceptionOrNull()
                tvDownloadStatus.text = "Download failed: ${error?.message ?: "unknown error"}"
            }

            isDownloadingModel = false
            updateInteractiveControls()
        }
    }

    private suspend fun refreshModelStateMessage() {
        val path = gemmaEngine.modelPath()
        when {
            gemmaEngine.hasModel() && gemmaEngine.hasRuntime() -> {
                setReadyState(
                    modelMessage = "Model loaded from ${path?.let { File(it).name } ?: "disk"} " +
                        "(${gemmaEngine.runtimeModeLabel()} runtime)",
                    statusMessage = "Tap Speak or run typed demo command.",
                )
            }

            gemmaEngine.hasModel() -> {
                setReadyState(
                    modelMessage = "Model file found, but runtime init failed. Check LiteRT SDK/API compatibility.",
                    statusMessage = "You can still use data collection and typed demo.",
                )
            }

            else -> {
                setReadyState(
                    modelMessage = "No model file found. Download model or place it in external files.",
                    statusMessage = "Typed demo mode is available without model.",
                )
            }
        }
    }

    private fun formatBytes(bytes: Long): String {
        if (bytes < 1024) return "$bytes B"
        val kb = bytes / 1024.0
        if (kb < 1024) return String.format(Locale.US, "%.1f KB", kb)
        val mb = kb / 1024.0
        if (mb < 1024) return String.format(Locale.US, "%.1f MB", mb)
        val gb = mb / 1024.0
        return String.format(Locale.US, "%.2f GB", gb)
    }

    private fun ensurePermissions() {
        val needed = arrayOf(
            Manifest.permission.RECORD_AUDIO,
            Manifest.permission.READ_CONTACTS,
            Manifest.permission.CAMERA,
        ).filter { permission ->
            ContextCompat.checkSelfPermission(this, permission) != PackageManager.PERMISSION_GRANTED
        }
        if (needed.isNotEmpty()) {
            ActivityCompat.requestPermissions(this, needed.toTypedArray(), 2001)
        }
    }

    private fun setLoadingState(message: String) {
        progressBar.visibility = View.VISIBLE
        btnRecord.isEnabled = false
        tvModelStatus.text = message
        setStatus("Initializing...")
        updateInteractiveControls()
    }

    private fun setProcessingState(message: String) {
        progressBar.visibility = View.VISIBLE
        setStatus(message)
        updateInteractiveControls()
    }

    private fun setReadyState(modelMessage: String, statusMessage: String) {
        progressBar.visibility = View.INVISIBLE
        tvModelStatus.text = modelMessage
        setStatus(statusMessage)
        updateInteractiveControls()
    }

    private fun setStatus(message: String) {
        tvStatus.text = message
    }

    private fun updateInteractiveControls() {
        val enableActions = !isBusy && !isDownloadingModel
        btnRecord.isEnabled = enableActions
        btnRunDemoCommand.isEnabled = enableActions
        btnDownloadModel.isEnabled = !isDownloadingModel
    }
}
