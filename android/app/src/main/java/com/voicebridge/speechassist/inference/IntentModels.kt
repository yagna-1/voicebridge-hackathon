package com.voicebridge.speechassist.inference

enum class IntentType {
    SEND_MESSAGE,
    CALL,
    SET_ALARM,
    READ_MESSAGES,
    OPEN_APP,
    TAKE_PHOTO,
    READ_TEXT,
    UNKNOWN,
}

data class UserIntent(
    val type: IntentType,
    val params: Map<String, String> = emptyMap(),
)
