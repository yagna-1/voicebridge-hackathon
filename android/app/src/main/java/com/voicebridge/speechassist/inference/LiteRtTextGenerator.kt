package com.voicebridge.speechassist.inference

import android.content.Context
import android.util.Log

/**
 * Reflection-based adapter for LiteRT-LM.
 *
 * We avoid direct compile-time binding to keep this project stable across SDK API revisions.
 * If reflection fails, callers should fall back to deterministic parsing.
 */
internal class LiteRtTextGenerator(private val context: Context) {

    private val tag = "LiteRtTextGenerator"
    private var runtime: Any? = null
    private var generationConfigClass: Class<*>? = null

    fun initialize(modelPath: String): Boolean {
        release()
        return runCatching {
            val modelConfigClass = Class.forName("com.google.ai.edge.litert.lm.ModelConfig")
            val modelBuilder = modelConfigClass.getMethod("builder").invoke(null)
            invokeBuilderSetter(modelBuilder, "setModelPath", modelPath)
            invokeBuilderSetter(modelBuilder, "setMaxTokens", 512)
            invokeBuilderSetter(modelBuilder, "setNumThreads", 4)
            val modelConfig = modelBuilder.javaClass.getMethod("build").invoke(modelBuilder)

            val runtimeClass = Class.forName("com.google.ai.edge.litert.lm.LiteRTLM")
            val createMethod = runtimeClass.methods.firstOrNull { method ->
                method.name == "create" && method.parameterTypes.size == 2
            } ?: error("Could not find LiteRTLM.create(context, config)")
            runtime = createMethod.invoke(null, context, modelConfig)

            generationConfigClass = Class.forName("com.google.ai.edge.litert.lm.GenerationConfig")
            Log.d(tag, "LiteRT runtime initialized with reflection.")
            true
        }.getOrElse { error ->
            Log.w(tag, "LiteRT runtime unavailable: ${error.message}")
            release()
            false
        }
    }

    fun generate(
        prompt: String,
        maxNewTokens: Int = 96,
        temperature: Float = 0.1f,
    ): String? {
        val engine = runtime ?: return null
        val generationConfig = buildGenerationConfig(maxNewTokens, temperature)

        val methods = engine.javaClass.methods.filter { it.name == "generate" || it.name == "generateText" }
        for (method in methods) {
            try {
                val paramCount = method.parameterTypes.size
                val result = when (paramCount) {
                    1 -> {
                        if (method.parameterTypes[0] == String::class.java) {
                            method.invoke(engine, prompt)
                        } else {
                            null
                        }
                    }

                    2 -> {
                        val first = method.parameterTypes[0] == String::class.java
                        val secondMatches = generationConfig != null && method.parameterTypes[1].isInstance(generationConfig)
                        if (first && secondMatches) {
                            method.invoke(engine, prompt, generationConfig)
                        } else {
                            null
                        }
                    }

                    else -> null
                }
                val normalized = normalizeGenerationResult(result)
                if (!normalized.isNullOrBlank()) return normalized
            } catch (_: Exception) {
                // Keep trying available overloads.
            }
        }
        return null
    }

    fun release() {
        runtime?.let { engine ->
            runCatching {
                val closeMethod = engine.javaClass.methods.firstOrNull {
                    it.name == "close" && it.parameterTypes.isEmpty()
                }
                closeMethod?.invoke(engine)
            }
        }
        runtime = null
        generationConfigClass = null
    }

    private fun buildGenerationConfig(maxNewTokens: Int, temperature: Float): Any? {
        val configClass = generationConfigClass ?: return null
        return runCatching {
            val builder = configClass.getMethod("builder").invoke(null)
            invokeBuilderSetter(builder, "setMaxNewTokens", maxNewTokens)
            invokeBuilderSetter(builder, "setMaxTokens", maxNewTokens)
            invokeBuilderSetter(builder, "setTemperature", temperature)
            invokeBuilderSetter(builder, "setTopK", 1)
            builder.javaClass.getMethod("build").invoke(builder)
        }.getOrNull()
    }

    private fun normalizeGenerationResult(result: Any?): String? {
        if (result == null) return null
        if (result is String) return result
        if (result is CharSequence) return result.toString()

        try {
            val textMethod = result.javaClass.methods.firstOrNull {
                (it.name == "getText" || it.name == "text") && it.parameterTypes.isEmpty()
            }
            val value = textMethod?.invoke(result)
            if (value is String && value.isNotBlank()) return value
        } catch (_: Exception) {
            // Fall through to string conversion below.
        }

        return result.toString()
    }

    private fun invokeBuilderSetter(builder: Any, name: String, value: Any): Boolean {
        val method = builder.javaClass.methods.firstOrNull { candidate ->
            candidate.name == name &&
                candidate.parameterTypes.size == 1 &&
                isCompatibleParameter(candidate.parameterTypes[0], value)
        } ?: return false

        val castValue = when (method.parameterTypes[0]) {
            Int::class.javaPrimitiveType, Int::class.java -> (value as Number).toInt()
            Long::class.javaPrimitiveType, Long::class.java -> (value as Number).toLong()
            Float::class.javaPrimitiveType, Float::class.java -> (value as Number).toFloat()
            Double::class.javaPrimitiveType, Double::class.java -> (value as Number).toDouble()
            else -> value
        }
        method.invoke(builder, castValue)
        return true
    }

    private fun isCompatibleParameter(parameterType: Class<*>, value: Any): Boolean {
        if (parameterType.isAssignableFrom(value.javaClass)) return true
        if (parameterType == Int::class.javaPrimitiveType || parameterType == Int::class.java) {
            return value is Number
        }
        if (parameterType == Long::class.javaPrimitiveType || parameterType == Long::class.java) {
            return value is Number
        }
        if (parameterType == Float::class.javaPrimitiveType || parameterType == Float::class.java) {
            return value is Number
        }
        if (parameterType == Double::class.javaPrimitiveType || parameterType == Double::class.java) {
            return value is Number
        }
        if (parameterType == Boolean::class.javaPrimitiveType || parameterType == Boolean::class.java) {
            return value is Boolean
        }
        return false
    }
}
