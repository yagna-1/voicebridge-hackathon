package com.voicebridge.speechassist.inference

import android.content.Context
import android.util.Log
import com.voicebridge.speechassist.model.ModelDownloadConfig
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import kotlin.math.roundToInt

class GemmaInferenceEngine(private val context: Context) {

    private enum class RuntimeMode {
        NONE,
        MODERN,
        LEGACY,
    }

    private val tag = "GemmaInferenceEngine"
    private val modernRuntime = LiteRtConversationRuntime(context)
    private val legacyRuntime = LiteRtTextGenerator(context)
    private val modelFileName = ModelDownloadConfig.MODEL_FILE_NAME
    private var resolvedModelPath: String? = null
    private var runtimeMode = RuntimeMode.NONE

    suspend fun initialize() = withContext(Dispatchers.IO) {
        reloadModelFromDisk()
    }

    suspend fun reloadModelFromDisk() = withContext(Dispatchers.IO) {
        modernRuntime.release()
        legacyRuntime.release()
        resolvedModelPath = resolveModelPath()
        runtimeMode = RuntimeMode.NONE
        if (resolvedModelPath == null) {
            Log.w(
                tag,
                "No model file found. Place $modelFileName in app external files directory " +
                    "or wire download-on-first-run before production demo.",
            )
        } else {
            val path = resolvedModelPath ?: return@withContext
            runtimeMode = when {
                modernRuntime.initialize(path) -> RuntimeMode.MODERN
                legacyRuntime.initialize(path) -> RuntimeMode.LEGACY
                else -> RuntimeMode.NONE
            }
            Log.d(
                tag,
                "Model path resolved: $path | runtime mode: ${runtimeMode.name}",
            )
        }
    }

    fun hasModel(): Boolean = resolvedModelPath != null

    fun hasRuntime(): Boolean = runtimeMode != RuntimeMode.NONE

    fun modelPath(): String? = resolvedModelPath

    fun expectedModelFile(): File = File(context.getExternalFilesDir(null), modelFileName)

    fun runtimeModeLabel(): String = runtimeMode.name.lowercase(Locale.US)

    suspend fun transcribe(audioPcm: FloatArray): String = withContext(Dispatchers.IO) {
        if (audioPcm.isEmpty()) return@withContext ""
        if (resolvedModelPath == null) {
            return@withContext ""
        }

        return@withContext when (runtimeMode) {
            RuntimeMode.MODERN -> {
                val prompt = "Transcribe this audio exactly as spoken. Output only the transcription text."
                val wavBytes = pcmFloatToWavBytes(audioPcm, sampleRate = 16000)
                val generated = modernRuntime.transcribeAudio(wavBytes, prompt).orEmpty()
                normalizeTranscription(generated)
            }

            RuntimeMode.LEGACY -> {
                Log.d(tag, "Legacy runtime does not support current audio path in this scaffold.")
                ""
            }

            RuntimeMode.NONE -> ""
        }
    }

    suspend fun parseIntent(transcription: String): UserIntent = withContext(Dispatchers.Default) {
        val text = transcription.lowercase(Locale.US).trim()
        if (text.isBlank()) return@withContext UserIntent(IntentType.UNKNOWN)

        parseIntentWithRuntime(text)?.let { parsed ->
            if (parsed.type != IntentType.UNKNOWN) return@withContext parsed
        }

        // Deterministic fallback parser for reliable demo behavior.
        if (text.contains("send") && text.contains("message")) {
            val recipient = extractAfterKeyword(text, "to")
            val message = extractAfterKeyword(text, "saying")
            return@withContext UserIntent(
                type = IntentType.SEND_MESSAGE,
                params = buildMap {
                    recipient?.let { put("recipient", it) }
                    message?.let { put("message_text", it) }
                },
            )
        }

        if (text.startsWith("call ") || text.contains(" call ")) {
            val contact = extractAfterKeyword(text, "call")
            return@withContext UserIntent(
                type = IntentType.CALL,
                params = buildMap { contact?.let { put("contact_name", it) } },
            )
        }

        if (text.contains("alarm") || text.contains("reminder")) {
            val time = extractAfterKeyword(text, "for")
            return@withContext UserIntent(
                type = IntentType.SET_ALARM,
                params = buildMap { time?.let { put("time", it) } },
            )
        }

        if (text.contains("read") && text.contains("message")) {
            return@withContext UserIntent(IntentType.READ_MESSAGES)
        }

        if (text.startsWith("open ") || text.contains("open ")) {
            val appName = extractAfterKeyword(text, "open")
            return@withContext UserIntent(
                type = IntentType.OPEN_APP,
                params = buildMap { appName?.let { put("app_name", it) } },
            )
        }

        if (text.contains("take a photo") || text.contains("take a picture") || text.contains("camera")) {
            return@withContext UserIntent(IntentType.TAKE_PHOTO)
        }

        if (text.contains("read text") || text.contains("read this") || text.contains("sign")) {
            return@withContext UserIntent(IntentType.READ_TEXT)
        }

        UserIntent(IntentType.UNKNOWN)
    }

    fun release() {
        modernRuntime.release()
        legacyRuntime.release()
        runtimeMode = RuntimeMode.NONE
    }

    private fun resolveModelPath(): String? {
        val externalFile = File(context.getExternalFilesDir(null), modelFileName)
        if (externalFile.exists()) return externalFile.absolutePath

        val cacheFile = File(context.cacheDir, modelFileName)
        if (cacheFile.exists()) return cacheFile.absolutePath

        return null
    }

    private fun parseIntentWithRuntime(text: String): UserIntent? {
        if (runtimeMode == RuntimeMode.NONE) return null
        val prompt = """
            Parse the user command into strict JSON only.
            Allowed intents: SEND_MESSAGE, CALL, SET_ALARM, READ_MESSAGES, OPEN_APP, TAKE_PHOTO, READ_TEXT, UNKNOWN.
            Output format:
            {"intent":"SEND_MESSAGE","params":{"recipient":"mom","message_text":"I am home"}}
            User command: "$text"
        """.trimIndent()

        val response = when (runtimeMode) {
            RuntimeMode.MODERN -> modernRuntime.generateText(prompt)
            RuntimeMode.LEGACY -> legacyRuntime.generate(prompt, maxNewTokens = 120, temperature = 0.1f)
            RuntimeMode.NONE -> null
        } ?: return null

        parseIntentJsonResponse(response)?.let { return it }
        return null
    }

    private fun parseIntentJsonResponse(response: String): UserIntent? {
        val jsonPayload = extractJsonPayload(response)
        if (jsonPayload == null) {
            Log.w(tag, "Runtime response did not contain JSON: $response")
            return null
        }

        // First try strict JSON parsing.
        try {
            val root = JSONObject(jsonPayload)
            val intentRaw = root.optString("intent", "UNKNOWN")
            val paramsObject = root.optJSONObject("params")
            val params = mutableMapOf<String, String>()
            if (paramsObject != null) {
                val keys = paramsObject.keys()
                while (keys.hasNext()) {
                    val key = keys.next()
                    params[key] = paramsObject.optString(key, "")
                }
            }
            return UserIntent(mapIntent(intentRaw), params.filterValues { it.isNotBlank() })
        } catch (_: Exception) {
            // Continue to tolerant regex fallback.
        }

        // Fallback parse for slightly malformed JSON.
        val intentRaw = Regex("\"intent\"\\s*:\\s*\"([A-Z_]+)\"")
            .find(jsonPayload)
            ?.groupValues
            ?.get(1)
            ?: return null

        val params = mutableMapOf<String, String>()
        listOf("recipient", "message_text", "contact_name", "time", "app_name").forEach { key ->
            Regex("\"$key\"\\s*:\\s*\"([^\"]+)\"")
                .find(jsonPayload)
                ?.groupValues
                ?.get(1)
                ?.let { params[key] = it }
        }
        return UserIntent(mapIntent(intentRaw), params)
    }

    private fun extractJsonPayload(raw: String): String? {
        val start = raw.indexOf('{')
        val end = raw.lastIndexOf('}')
        if (start < 0 || end <= start) return null
        return raw.substring(start, end + 1)
    }

    private fun mapIntent(rawIntent: String): IntentType {
        return when (rawIntent.uppercase(Locale.US)) {
            "SEND_MESSAGE" -> IntentType.SEND_MESSAGE
            "CALL" -> IntentType.CALL
            "SET_ALARM" -> IntentType.SET_ALARM
            "READ_MESSAGES" -> IntentType.READ_MESSAGES
            "OPEN_APP" -> IntentType.OPEN_APP
            "TAKE_PHOTO" -> IntentType.TAKE_PHOTO
            "READ_TEXT" -> IntentType.READ_TEXT
            else -> IntentType.UNKNOWN
        }
    }

    private fun normalizeTranscription(raw: String): String {
        return raw
            .replace("\n", " ")
            .trim()
            .removePrefix("\"")
            .removeSuffix("\"")
            .trim()
    }

    private fun pcmFloatToWavBytes(audioPcm: FloatArray, sampleRate: Int): ByteArray {
        val pcmShort = ShortArray(audioPcm.size)
        for (i in audioPcm.indices) {
            val clamped = audioPcm[i].coerceIn(-1f, 1f)
            pcmShort[i] = (clamped * 32767f).roundToInt().toShort()
        }

        val numChannels = 1
        val bitsPerSample = 16
        val dataSize = pcmShort.size * 2
        val byteRate = sampleRate * numChannels * bitsPerSample / 8
        val blockAlign = numChannels * bitsPerSample / 8

        val buffer = ByteBuffer.allocate(44 + dataSize).order(ByteOrder.LITTLE_ENDIAN)
        buffer.put("RIFF".toByteArray(Charsets.US_ASCII))
        buffer.putInt(36 + dataSize)
        buffer.put("WAVE".toByteArray(Charsets.US_ASCII))
        buffer.put("fmt ".toByteArray(Charsets.US_ASCII))
        buffer.putInt(16)
        buffer.putShort(1.toShort())
        buffer.putShort(numChannels.toShort())
        buffer.putInt(sampleRate)
        buffer.putInt(byteRate)
        buffer.putShort(blockAlign.toShort())
        buffer.putShort(bitsPerSample.toShort())
        buffer.put("data".toByteArray(Charsets.US_ASCII))
        buffer.putInt(dataSize)
        for (sample in pcmShort) buffer.putShort(sample)
        return buffer.array()
    }

    private fun extractAfterKeyword(text: String, keyword: String): String? {
        val index = text.indexOf(keyword)
        if (index < 0) return null
        val raw = text.substring(index + keyword.length).trim()
        if (raw.isBlank()) return null
        return raw
            .removePrefix("the ")
            .removePrefix("a ")
            .removePrefix("an ")
            .trim()
            .ifBlank { null }
    }
}
