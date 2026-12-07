package com.youtu.graphrag.shared.llm

/** Recovers JSON containers from model output while preserving the contents of quoted strings. */
internal class JsonRepair(
    private val text: String,
    start: Int,
) {
    private var position = start
    private val current: Char? get() = text.getOrNull(position)

    fun parse(): Any? = readValue(0)

    private fun readValue(depth: Int): Any? {
        // Model output is shallow. Bound recursion on arbitrary input.
        if (depth >= 128) return null
        skipWhitespace()
        return when (current) {
            '{' -> readObject(depth + 1)
            '[' -> readArray(depth + 1)
            '"', '\'', '“', '‘' -> readString()
            null, '}', ']', ',' -> null
            else -> readBareValue()
        }
    }

    private fun readObject(depth: Int): Map<String, Any?> {
        position++
        val fields = linkedMapOf<String, Any?>()
        while (true) {
            skipSeparators()
            if (atEnd('}')) break
            val key = readKey() ?: break
            skipWhitespace()
            if (current == ':') position++
            skipWhitespace()
            val start = position
            val value = readValue(depth)
            if (position > start) {
                fields[key] = value
            } else if (current == ',') {
                fields[key] = null
            } else {
                break
            }
        }
        return fields
    }

    private fun readArray(depth: Int): List<Any?> {
        position++
        val values = mutableListOf<Any?>()
        while (true) {
            skipSeparators()
            if (atEnd(']')) break
            val start = position
            val value = readValue(depth)
            if (position == start) break
            values.add(value)
        }
        return values
    }

    private fun atEnd(close: Char): Boolean {
        if (current == close) {
            position++
            return true
        }
        return current == null || current == '}' || current == ']'
    }

    private fun readKey(): String? {
        if (current in QUOTES) return readString()
        val start = position
        while (current?.let { it.isLetterOrDigit() || it in "_-." } == true) position++
        return text.substring(start, position).takeIf(String::isNotEmpty)
    }

    private fun readString(): String {
        val closing =
            when (val opening = text[position++]) {
                '“' -> '”'
                '‘' -> '’'
                else -> opening
            }
        return buildString {
            while (position < text.length) {
                val char = text[position++]
                if (char == closing) break
                if (char == '\\' && position < text.length) {
                    append(readEscape())
                } else {
                    append(char)
                }
            }
        }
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
        while (current?.let { it !in DELIMITERS && it !in QUOTES } == true) position++
        val token = text.substring(start, position).trim()
        return when (token.lowercase()) {
            "null", "none", "" -> null
            "true" -> true
            "false" -> false
            else -> token.toIntOrNull() ?: token.toLongOrNull() ?: token.toDoubleOrNull() ?: token
        }
    }

    private fun skipWhitespace() {
        while (current?.isWhitespace() == true) position++
    }

    private fun skipSeparators() {
        while (current?.let { it.isWhitespace() || it == ',' } == true) position++
    }

    private companion object {
        val QUOTES = setOf('"', '\'', '“', '‘')
        const val DELIMITERS = "{}[],:\n\r`"
    }
}
