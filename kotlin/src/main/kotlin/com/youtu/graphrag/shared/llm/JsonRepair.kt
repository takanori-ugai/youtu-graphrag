package com.youtu.graphrag.shared.llm

/** Recovers JSON containers from model output while preserving the contents of quoted strings. */
internal class JsonRepair(
    private val text: String,
    start: Int,
) {
    var position = start
        private set
    private val current: Char? get() = text.getOrNull(position)

    fun parse(): Any? = readValue(0).takeUnless { it === IncompleteValue }

    private fun readValue(depth: Int): Any? {
        // Model output is shallow. Bound recursion on arbitrary input.
        if (depth >= 128) return IncompleteValue
        skipTrivia()
        return when (current) {
            '{' -> readObject(depth + 1) ?: IncompleteValue
            '[' -> readArray(depth + 1) ?: IncompleteValue
            '"', '\'', '“', '‘' -> readString() ?: IncompleteValue
            null, '}', ']', ',', '`' -> IncompleteValue
            else -> readBareValue()
        }
    }

    private fun readObject(depth: Int): Map<String, Any?>? {
        position++
        val fields = linkedMapOf<String, Any?>()
        while (true) {
            skipTrivia(allowCommas = true)
            if (consume('}')) return fields
            val key = readKey() ?: break
            skipTrivia()
            if (current == ':') position++
            skipTrivia()
            val start = position
            val value = readValue(depth)
            if (value === IncompleteValue && (position != start || current != ',')) break
            fields[key] = value.takeUnless { it === IncompleteValue }
        }
        return fields.takeIf { it.isNotEmpty() }
    }

    private fun readArray(depth: Int): List<Any?>? {
        position++
        val values = mutableListOf<Any?>()
        while (true) {
            skipTrivia(allowCommas = true)
            if (consume(']')) return values
            val value = readValue(depth)
            if (value === IncompleteValue) break
            values.add(value)
        }
        return values.takeIf { it.isNotEmpty() }
    }

    private fun consume(close: Char): Boolean {
        if (current != close) return false
        position++
        return true
    }

    private fun readKey(): String? {
        if (current in QUOTES) return readString()
        val start = position
        while (current?.let { it.isLetterOrDigit() || it in "_-." } == true) position++
        return text.substring(start, position).takeIf(String::isNotEmpty)
    }

    private fun readString(): String? {
        val closing =
            when (val opening = text[position++]) {
                '“' -> '”'
                '‘' -> '’'
                else -> opening
            }
        val value = StringBuilder()
        while (position < text.length) {
            val char = text[position++]
            if (char == closing) return value.toString()
            if (char == '\\' && position < text.length) {
                value.append(readEscape())
            } else {
                value.append(char)
            }
        }
        return null
    }

    private fun readEscape(): String =
        when (val escaped = text[position++]) {
            'b' -> {
                "\b"
            }

            'f' -> {
                "\u000c"
            }

            'n' -> {
                "\n"
            }

            'r' -> {
                "\r"
            }

            't' -> {
                "\t"
            }

            '"', '\'', '/', '\\', '”', '’' -> {
                escaped.toString()
            }

            'u' -> {
                val code = text.substring(position, minOf(position + 4, text.length))
                val value = code.takeIf { it.length == 4 }?.toIntOrNull(16)
                if (value == null) {
                    "\\u"
                } else {
                    position += 4
                    value.toChar().toString()
                }
            }

            else -> {
                "\\$escaped"
            }
        }

    private fun readBareValue(): Any? {
        val start = position
        while (current?.let { it !in DELIMITERS && it !in QUOTES } == true) {
            if (current == '#' || (current == '/' && (text.startsWith("//", position) || text.startsWith("/*", position)))) {
                val value = parseBareToken(text.substring(start, position).trim())
                if (value !is String) return value
            }
            position++
        }
        return if (current == null || current == '`') IncompleteValue else parseBareToken(text.substring(start, position).trim())
    }

    private fun parseBareToken(token: String): Any? =
        when (token.lowercase()) {
            "null", "none", "" -> null
            "true" -> true
            "false" -> false
            else -> token.toIntOrNull() ?: token.toLongOrNull() ?: token.toDoubleOrNull() ?: token
        }

    private fun skipTrivia(allowCommas: Boolean = false) {
        while (position < text.length) {
            when {
                current?.isWhitespace() == true || (allowCommas && current == ',') -> {
                    position++
                }

                text.startsWith("/*", position) -> {
                    val end = text.indexOf("*/", position + 2)
                    position = if (end < 0) text.length else end + 2
                }

                current == '#' || text.startsWith("//", position) -> {
                    while (current != null && current != '\n' && current != '\r') position++
                }

                else -> {
                    return
                }
            }
        }
    }

    private companion object {
        val QUOTES = setOf('"', '\'', '“', '‘')
        const val DELIMITERS = "{}[],:\n\r`"
    }

    private object IncompleteValue
}
