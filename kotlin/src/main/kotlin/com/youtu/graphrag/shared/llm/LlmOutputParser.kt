package com.youtu.graphrag.shared.llm

import com.fasterxml.jackson.core.JsonParser
import com.fasterxml.jackson.databind.DeserializationFeature
import com.fasterxml.jackson.databind.ObjectMapper
import com.fasterxml.jackson.module.kotlin.registerKotlinModule

object LlmOutputParser {
    private val mapper: ObjectMapper =
        ObjectMapper()
            .registerKotlinModule()
            .configure(DeserializationFeature.FAIL_ON_UNKNOWN_PROPERTIES, false)
            .enable(DeserializationFeature.FAIL_ON_TRAILING_TOKENS)
            .enable(JsonParser.Feature.ALLOW_COMMENTS, JsonParser.Feature.ALLOW_YAML_COMMENTS)

    private val fenceRegex =
        Regex(
            pattern = "^\\s*```(?:\\s*\\w+)?\\s*\\n(?<body>[\\s\\S]*?)\\n\\s*```\\s*$",
            options = setOf(RegexOption.MULTILINE),
        )
    private val reasoningPrefix = Regex("""^<think>[\s\S]*?</think>\s*""", RegexOption.IGNORE_CASE)
    private val jsonFence = Regex("""```(?:json)?[ \t]*\n\s*(?=[{\[])""", RegexOption.IGNORE_CASE)
    private val containerStart = charArrayOf('{', '[')
    private val embeddedReader = mapper.readerFor(Any::class.java).without(DeserializationFeature.FAIL_ON_TRAILING_TOKENS)

    fun cleanLlmContent(text: String?): String {
        if (text == null) {
            return ""
        }

        var cleaned =
            text.replace("\r\n", "\n").replace("\r", "\n").trim {
                it.isWhitespace() || it in "\u200B\u200C\u200D\uFEFF"
            }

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
        if (!content.startsWith('{') && !content.startsWith('[')) {
            val fencedStart =
                jsonFence
                    .find(content)
                    ?.range
                    ?.last
                    ?.plus(1)
            if (fencedStart != null) return JsonRepair(content, fencedStart).parse()
        }

        return findEmbeddedContainer(content)
    }

    private fun findEmbeddedContainer(content: String): Any? {
        var start = content.indexOfAny(containerStart)
        if (start < 0) return null
        val characters = content.toCharArray()
        var repaired: Any? = null
        while (start >= 0) {
            runCatching {
                mapper.factory.createParser(characters, start, characters.size - start).use {
                    embeddedReader.readValue<Any>(it)
                }
            }.getOrNull()?.let { return it }

            val repair = JsonRepair(content, start)
            val candidate = repair.parse()
            if (repaired == null) repaired = candidate
            start = content.indexOfAny(containerStart, startIndex = maxOf(start + 1, repair.position))
        }
        return repaired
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
