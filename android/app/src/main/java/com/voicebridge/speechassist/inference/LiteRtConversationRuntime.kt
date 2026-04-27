package com.voicebridge.speechassist.inference

import android.content.Context
import android.util.Log
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig

internal class LiteRtConversationRuntime(private val context: Context) {

    private val tag = "LiteRtConversationRt"
    private var engine: Engine? = null

    fun initialize(modelPath: String): Boolean {
        release()
        return runCatching {
            val config = EngineConfig(
                modelPath = modelPath,
                backend = Backend.CPU(),
                audioBackend = Backend.CPU(),
                cacheDir = context.cacheDir.absolutePath,
            )
            val createdEngine = Engine(config)
            createdEngine.initialize()
            engine = createdEngine
            true
        }.getOrElse { error ->
            Log.w(tag, "Modern LiteRT initialization failed: ${error.message}")
            release()
            false
        }
    }

    fun generateText(prompt: String): String? {
        val activeEngine = engine ?: return null
        return runCatching {
            activeEngine.createConversation().use { conversation ->
                conversation.sendMessage(prompt).toString()
            }
        }.onFailure { error ->
            Log.w(tag, "generateText failed: ${error.message}")
        }.getOrNull()
    }

    fun transcribeAudio(audioBytes: ByteArray, prompt: String): String? {
        val activeEngine = engine ?: return null
        return runCatching {
            activeEngine.createConversation().use { conversation ->
                val content = Contents.of(
                    Content.AudioBytes(audioBytes),
                    Content.Text(prompt),
                )
                conversation.sendMessage(content).toString()
            }
        }.onFailure { error ->
            Log.w(tag, "transcribeAudio failed: ${error.message}")
        }.getOrNull()
    }

    fun release() {
        engine?.close()
        engine = null
    }
}
