package com.voicebridge.speechassist.actions

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.provider.AlarmClock
import android.provider.ContactsContract
import android.provider.Telephony
import android.util.Log
import com.voicebridge.speechassist.inference.IntentType
import com.voicebridge.speechassist.inference.UserIntent
import java.util.Locale

class ActionDispatcher(private val context: Context) {

    private val tag = "ActionDispatcher"

    fun dispatch(intent: UserIntent): ActionResult {
        return when (intent.type) {
            IntentType.SEND_MESSAGE -> sendMessage(intent.params)
            IntentType.CALL -> makeCall(intent.params)
            IntentType.SET_ALARM -> setAlarm(intent.params)
            IntentType.READ_MESSAGES -> readMessages()
            IntentType.OPEN_APP -> openApp(intent.params)
            IntentType.TAKE_PHOTO -> takePhoto()
            IntentType.READ_TEXT -> ActionResult.ReadText
            IntentType.UNKNOWN -> ActionResult.Failure("Could not understand that command.")
        }
    }

    private fun sendMessage(params: Map<String, String>): ActionResult {
        val recipient = params["recipient"] ?: return ActionResult.Failure("No recipient detected.")
        val messageText = params["message_text"] ?: return ActionResult.Failure("No message content detected.")

        val phone = resolveContact(recipient)
        val smsUri = Uri.parse("smsto:${phone ?: ""}")
        val intent = Intent(Intent.ACTION_SENDTO, smsUri).apply {
            putExtra("sms_body", messageText)
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        return try {
            context.startActivity(intent)
            ActionResult.Success("Message draft prepared for $recipient.")
        } catch (e: Exception) {
            Log.e(tag, "Failed to open messaging app", e)
            ActionResult.Failure("Could not open messaging app.")
        }
    }

    private fun makeCall(params: Map<String, String>): ActionResult {
        val contactName = params["contact_name"] ?: return ActionResult.Failure("No contact detected.")
        val phoneNumber = resolveContact(contactName)
            ?: return ActionResult.Failure("Contact '$contactName' not found.")

        val intent = Intent(Intent.ACTION_DIAL, Uri.parse("tel:$phoneNumber")).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        return try {
            context.startActivity(intent)
            ActionResult.Success("Dialing $contactName.")
        } catch (e: Exception) {
            Log.e(tag, "Failed to start dialer", e)
            ActionResult.Failure("Could not open dialer.")
        }
    }

    private fun setAlarm(params: Map<String, String>): ActionResult {
        val timeStr = params["time"] ?: return ActionResult.Failure("No time detected.")
        val parsed = parseTime(timeStr) ?: return ActionResult.Failure("Could not parse time '$timeStr'.")

        val intent = Intent(AlarmClock.ACTION_SET_ALARM).apply {
            putExtra(AlarmClock.EXTRA_HOUR, parsed.first)
            putExtra(AlarmClock.EXTRA_MINUTES, parsed.second)
            putExtra(AlarmClock.EXTRA_MESSAGE, "VoiceBridge reminder")
            putExtra(AlarmClock.EXTRA_SKIP_UI, false)
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        return try {
            context.startActivity(intent)
            ActionResult.Success("Alarm request created for ${parsed.first}:${parsed.second.toString().padStart(2, '0')}.")
        } catch (e: Exception) {
            Log.e(tag, "Failed to set alarm", e)
            ActionResult.Failure("Could not open alarm app.")
        }
    }

    private fun readMessages(): ActionResult {
        val intent = Intent(Intent.ACTION_MAIN).apply {
            addCategory(Intent.CATEGORY_DEFAULT)
            Telephony.Sms.getDefaultSmsPackage(context)?.let { setPackage(it) }
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        return try {
            context.startActivity(intent)
            ActionResult.Success("Opening messages.")
        } catch (e: Exception) {
            Log.e(tag, "Failed to open messages", e)
            ActionResult.Failure("Could not open messages.")
        }
    }

    private fun openApp(params: Map<String, String>): ActionResult {
        val appName = params["app_name"] ?: return ActionResult.Failure("No app name detected.")
        val packageName = resolveInstalledPackage(appName)
            ?: return ActionResult.Failure("Could not find app '$appName'.")

        val launchIntent = context.packageManager.getLaunchIntentForPackage(packageName)
            ?: return ActionResult.Failure("App '$appName' is not launchable.")

        return try {
            launchIntent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            context.startActivity(launchIntent)
            ActionResult.Success("Opening $appName.")
        } catch (e: Exception) {
            Log.e(tag, "Failed to launch app", e)
            ActionResult.Failure("Could not open $appName.")
        }
    }

    private fun takePhoto(): ActionResult {
        val intent = Intent(android.provider.MediaStore.ACTION_IMAGE_CAPTURE).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        return try {
            context.startActivity(intent)
            ActionResult.Success("Opening camera.")
        } catch (e: Exception) {
            Log.e(tag, "Failed to open camera", e)
            ActionResult.Failure("Could not open camera.")
        }
    }

    private fun resolveContact(name: String): String? {
        val uri = ContactsContract.CommonDataKinds.Phone.CONTENT_URI
        val projection = arrayOf(
            ContactsContract.CommonDataKinds.Phone.DISPLAY_NAME,
            ContactsContract.CommonDataKinds.Phone.NUMBER,
        )
        val selection = "${ContactsContract.CommonDataKinds.Phone.DISPLAY_NAME} LIKE ?"
        val selectionArgs = arrayOf("%$name%")
        return try {
            context.contentResolver.query(uri, projection, selection, selectionArgs, null)?.use { cursor ->
                if (cursor.moveToFirst()) {
                    val index = cursor.getColumnIndex(ContactsContract.CommonDataKinds.Phone.NUMBER)
                    if (index >= 0) cursor.getString(index) else null
                } else {
                    null
                }
            }
        } catch (se: SecurityException) {
            Log.w(tag, "READ_CONTACTS permission missing while resolving contact")
            null
        }
    }

    private fun resolveInstalledPackage(appName: String): String? {
        val lower = appName.lowercase(Locale.US)
        val launchIntent = Intent(Intent.ACTION_MAIN, null).apply {
            addCategory(Intent.CATEGORY_LAUNCHER)
        }
        val matches = context.packageManager.queryIntentActivities(launchIntent, 0)
        val byLabel = matches.firstOrNull { info ->
            val label = info.loadLabel(context.packageManager).toString().lowercase(Locale.US)
            label.contains(lower)
        }
        return byLabel?.activityInfo?.packageName
    }

    private fun parseTime(timeStr: String): Pair<Int, Int>? {
        val lower = timeStr.lowercase(Locale.US).trim()

        Regex("(\\d{1,2}):(\\d{2})").find(lower)?.let {
            val hour = it.groupValues[1].toInt()
            val minute = it.groupValues[2].toInt()
            return if (hour in 0..23 && minute in 0..59) Pair(hour, minute) else null
        }

        Regex("(\\d{1,2})\\s*(am|pm)").find(lower)?.let {
            var hour = it.groupValues[1].toInt()
            val ampm = it.groupValues[2]
            if (hour !in 1..12) return null
            if (ampm == "pm" && hour != 12) hour += 12
            if (ampm == "am" && hour == 12) hour = 0
            return Pair(hour, 0)
        }

        val numbers = mapOf(
            "one" to 1, "two" to 2, "three" to 3, "four" to 4, "five" to 5, "six" to 6,
            "seven" to 7, "eight" to 8, "nine" to 9, "ten" to 10, "eleven" to 11, "twelve" to 12,
            "noon" to 12, "midnight" to 0,
        )
        for ((word, value) in numbers) {
            if (!lower.contains(word)) continue
            if (value == 0 || value == 12 && (word == "noon" || word == "midnight")) {
                return Pair(value, 0)
            }
            val isPm = lower.contains("pm") || lower.contains("evening") || lower.contains("night") ||
                lower.contains("afternoon")
            val normalizedHour = if (isPm && value < 12) value + 12 else value
            return Pair(normalizedHour, 0)
        }
        return null
    }
}

sealed class ActionResult {
    data class Success(val message: String) : ActionResult()
    data class Failure(val error: String) : ActionResult()
    data object ReadText : ActionResult()
}
