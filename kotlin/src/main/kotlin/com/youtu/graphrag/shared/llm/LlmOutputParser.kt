package com.youtu.graphrag.shared.llm

import com.fasterxml.jackson.databind.DeserializationFeature
import com.fasterxml.jackson.databind.ObjectMapper
import com.fasterxml.jackson.module.kotlin.registerKotlinModule

object LlmOutputParser {
    private val mapper: ObjectMapper =
        ObjectMapper()
            .registerKotlinModule()
            .configure(DeserializationFeature.FAIL_ON_UNKNOWN_PROPERTIES, false)
            .enable(DeserializationFeature.FAIL_ON_TRAILING_TOKENS)

    private val fenceRegex =
        Regex(
            pattern = "^\\s*```(?:\\s*\\w+)?\\s*\\n(?<body>[\\s\\S]*?)\\n\\s*```\\s*$",
            options = setOf(RegexOption.MULTILINE),
        )
    private val zeroWidthRegex = Regex("[\\u200B-\\u200D\\uFEFF]")
    private val reasoningPrefix = Regex("""^<think>[\s\S]*?</think>\s*""", RegexOption.IGNORE_CASE)
    private val jsonFence = Regex("""```(?:json)?[ \t]*\n\s*(?=[{\[])""", RegexOption.IGNORE_CASE)

    fun cleanLlmContent(text: String?): String {
        if (text == null) {
            return ""
        }

        var cleaned = text.replace("\r\n", "\n").replace("\r", "\n").trim()
        cleaned = zeroWidthRegex.replace(cleaned, "")

        val fenced = fenceRegex.matchEntire(cleaned)
        cleaned =
            if (fenced != null) {
                fenced.groups["body"]
                    ?.value
                    ?.trim()
                    .orEmpty()
            } else if (cleaned.startsWith("```") && cleaned.endsWith("```") && cleaned.length >= 6) {
                cleaned.substring(3, cleaned.length - 3).trim()
            } else {
                cleaned
            }

        if (cleaned.lowercase().startsWith("json\n")) {
            cleaned = cleaned.substringAfter('\n').trim()
        }

        return cleaned
    }

    fun parseJsonValue(rawText: String?): Any? {
        val cleaned = cleanLlmContent(rawText)
        if (cleaned.isBlank()) {
            return null
        }

        tryParse(cleaned)?.let { return it }

        val content = cleaned.replaceFirst(reasoningPrefix, "").trimStart()
        val start =
            if (content.startsWith('{') || content.startsWith('[')) {
                0
            } else {
                jsonFence
                    .find(content)
                    ?.range
                    ?.last
                    ?.plus(1)
                    ?: content.indexOfFirst { it == '{' || it == '[' }
            }
        if (start < 0) return null

        return JsonRepair(content, start).parse()
    }

    fun parseJsonObject(rawText: String?): Map<String, Any?>? {
        val parsed = parseJsonValue(rawText) ?: return null
        if (parsed !is Map<*, *>) {
            return null
        }

        return parsed.entries.associate { (key, value) ->
            key.toString() to value
        }
    }

    private fun tryParse(candidate: String): Any? =
        runCatching {
            mapper.readValue(candidate, Any::class.java)
        }.getOrNull()
}
