package com.youtu.graphrag.shared.llm

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class LlmOutputParserTest {
    @Test
    fun `clean llm content strips code fence and json prefix`() {
        val raw = "```json\n{\"a\":1}\n```"

        val cleaned = LlmOutputParser.cleanLlmContent(raw)

        assertEquals("{\"a\":1}", cleaned)
    }

    @Test
    fun `parse json value extracts first json block from prefixed text`() {
        val raw = "Here is the output:\n{\"sub_questions\":[{\"sub-question\":\"Q1\"}],\"involved_types\":{\"nodes\":[]}}"

        val parsed = LlmOutputParser.parseJsonObject(raw)

        assertNotNull(parsed)
        assertTrue(parsed.containsKey("sub_questions"))
    }

    @Test
    fun `prefers embedded JSON objects and arrays over bracketed prose`() {
        val prefix = "Here is [draft] output: "
        assertEquals(
            mapOf("sub_questions" to listOf("Where?")),
            LlmOutputParser.parseJsonValue(prefix + """{"sub_questions":["Where?"]}"""),
        )
        assertEquals(listOf("Where?"), LlmOutputParser.parseJsonValue(prefix + """["Where?"]"""))
    }

    @Test
    fun `rejects truncated objects without values and preserves valid empty objects`() {
        assertNull(LlmOutputParser.parseJsonObject("{"))
        assertNull(LlmOutputParser.parseJsonObject("""{"triples":["""))
        assertEquals(emptyMap(), LlmOutputParser.parseJsonObject("{}"))
    }

    @Test
    fun `omits unfinished quoted and bare values while retaining earlier fields`() {
        for (unfinished in listOf("\"Ac", "Ac")) {
            val raw = """{"first":"Acme","unfinished":$unfinished"""
            assertEquals(mapOf("first" to "Acme"), LlmOutputParser.parseJsonObject(raw))
        }
    }

    @Test
    fun `parse json value repairs trailing commas and python literals`() {
        val raw = "{'sub_questions':[{'sub-question':'Q1',},], 'involved_types': {'nodes': None, 'relations': [], 'attributes': []},}"

        val parsed = LlmOutputParser.parseJsonObject(raw)

        assertNotNull(parsed)
        assertTrue(parsed.containsKey("sub_questions"))
    }

    @Test
    fun `parses comments without removing fields or changing quoted comment markers`() {
        val raw =
            """
            {/* block comment */ "a": "https://example.com/#fragment /* text */",
              // line comment
              "b": 2,
              # hash comment
              "c": 3}
            """.trimIndent()

        assertEquals(
            mapOf("a" to "https://example.com/#fragment /* text */", "b" to 2, "c" to 3),
            LlmOutputParser.parseJsonObject(raw),
        )
    }

    @Test
    fun `repairs commented JSON with unquoted keys and a truncated array`() {
        val raw = "{/* extraction */ count: 1/* one triple */, triples: [[\"Alice\", // relation\n \"works_at\", \"Acme\"]"

        assertEquals(
            mapOf("count" to 1, "triples" to listOf(listOf("Alice", "works_at", "Acme"))),
            LlmOutputParser.parseJsonObject(raw),
        )
    }

    @Test
    fun `preserves zero width characters in valid JSON strings after cleaning`() {
        val value = "👩\u200D💻\u200B\u200C\uFEFF"
        val raw = "\uFEFF```json\n{\"value\":\"$value\"}\n```"

        assertEquals(mapOf("value" to value), LlmOutputParser.parseJsonObject(LlmOutputParser.cleanLlmContent(raw)))
    }

    @Test
    fun `recovers truncated extraction with unquoted keys and missing commas`() {
        val raw =
            """
            <think>Example: [irrelevant]</think>
            Result [draft]:
            ```json
            {triples: [[“Alice” "works_at", Acme Corporation], ["Bob", "joined", 'Acme Corporation']
            """.trimIndent()

        assertEquals(
            mapOf("triples" to listOf(listOf("Alice", "works_at", "Acme Corporation"), listOf("Bob", "joined", "Acme Corporation"))),
            LlmOutputParser.parseJsonObject(raw),
        )
    }

    @Test
    fun `repair preserves quoted literals punctuation and escapes`() {
        val raw = """{"attributes": {"Alice": ["True, None, and \"quoted\" text",]}, entity_types: None}"""
        val parsed = assertNotNull(LlmOutputParser.parseJsonObject(raw))

        assertEquals(mapOf("Alice" to listOf("True, None, and \"quoted\" text")), parsed["attributes"])
        assertTrue(parsed.containsKey("entity_types"))
        assertNull(parsed["entity_types"])
    }

    @Test
    fun `parse json value returns null on non json output`() {
        val parsed = LlmOutputParser.parseJsonObject("not valid json at all")
        assertNull(parsed)
    }
}
