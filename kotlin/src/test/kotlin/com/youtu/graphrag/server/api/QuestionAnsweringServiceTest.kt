package com.youtu.graphrag.server.api

import com.fasterxml.jackson.databind.ObjectMapper
import com.fasterxml.jackson.module.kotlin.registerKotlinModule
import com.youtu.graphrag.shared.config.ConfigManager
import com.youtu.graphrag.shared.llm.LlmClient
import com.youtu.graphrag.shared.retriever.IrcotPromptSource
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.jsonObject
import java.nio.file.Files
import java.nio.file.Path
import kotlin.io.path.createDirectories
import kotlin.io.path.exists
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

class QuestionAnsweringServiceTest {
    private val emptyExtractionClient =
        object : com.youtu.graphrag.shared.llm.LlmClient {
            override fun complete(prompt: String): String = "{}"
        }

    private val mapper = ObjectMapper().registerKotlinModule()

    @Test
    fun `backend uses numbered evidence and the same chunk limit in prompts and response`() {
        val root = createRootDir()
        val config = createTestConfig(root)
        config.overrideConfig(
            mapOf(
                "embeddings" to mapOf("provider" to "hash"),
                "prompts" to
                    mapOf(
                        "decomposition" to mapOf("general" to "DECOMPOSE::{question}"),
                        "retrieval" to mapOf("general" to "ANSWER::{question}\n{context}"),
                    ),
            ),
        )
        val graph = root.resolve("output/graphs/demo_new.json")
        graph.parent.createDirectories()
        Files.writeString(graph, "[]")
        val chunks = root.resolve("output/chunks/demo.txt")
        chunks.parent.createDirectories()
        Files.writeString(
            chunks,
            (1..12).joinToString("\n") { index ->
                val content = if (index == 1) "  Evidence 1" else "Evidence $index"
                "id: id-$index\tChunk: $content"
            },
        )

        val prompts = mutableListOf<String>()
        val service =
            QuestionAnsweringService(
                config = config,
                rootDir = root,
                llmClient =
                    object : LlmClient {
                        override fun complete(prompt: String): String =
                            when {
                                prompt.startsWith("DECOMPOSE::") -> {
                                    """{"sub_questions":[{"sub-question":"Question"}]}"""
                                }

                                else -> {
                                    prompts.add(prompt)
                                    if (prompt.contains("Previous Thoughts:")) "So the answer is: Done" else "Initial answer"
                                }
                            }
                    },
            )
        val response = runBlocking { service.answerQuestion("demo", "Question") }

        val expectedChunks = listOf("[Chunk 1]   Evidence 1") + (2..10).map { "[Chunk $it] Evidence $it" }
        val context = "=== Triples ===\n\n=== Chunks ===\n" + expectedChunks.joinToString("\n---\n")
        assertEquals("ANSWER::Question\n$context", prompts[0])
        assertTrue(prompts[1].contains("Current Question: Question\nCurrent Iteration Query: Question\nKnowledge Context:\n$context"))
        assertTrue(prompts[1].contains("Previous Thoughts: Initial: Initial answer"))
        assertEquals(expectedChunks, response.retrievedChunks)
        assertEquals("Done", response.answer)
    }

    @Test
    fun `CLI uses empty evidence messages and final section headings`() {
        val root = createRootDir()
        val config = createTestConfig(root)
        config.overrideConfig(
            mapOf(
                "triggers" to mapOf("mode" to "agent"),
                "prompts" to
                    mapOf(
                        "decomposition" to mapOf("general" to "DECOMPOSE::{question}"),
                        "retrieval" to mapOf("general" to "ANSWER::{question}\n{context}"),
                    ),
            ),
        )
        val graph = root.resolve("output/graphs/demo_new.json")
        graph.parent.createDirectories()
        Files.writeString(graph, "[]")

        val prompts = mutableListOf<String>()
        val service =
            QuestionAnsweringService(
                config = config,
                rootDir = root,
                ircotPromptSource = IrcotPromptSource.MAIN,
                llmClient =
                    object : LlmClient {
                        override fun complete(prompt: String): String =
                            when {
                                prompt.startsWith("DECOMPOSE::") -> {
                                    """{"sub_questions":[{"sub-question":"Question"}]}"""
                                }

                                else -> {
                                    prompts.add(prompt)
                                    if (prompt.contains("Previous Thoughts:")) "So the answer is: Done" else "Answer"
                                }
                            }
                    },
            )
        val response = runBlocking { service.answerQuestion("demo", "Question") }

        assertEquals(
            "ANSWER::Question\n=== Triples ===\nNo relevant information found\n=== Chunks ===\nNo relevant chunks found",
            prompts[0],
        )
        assertTrue(prompts[1].contains("=== Triples ===\nNo relevant information found\n=== Chunks ===\n"))
        assertEquals("ANSWER::Question\n=== Final Triples ===\nNo relevant information found\n=== Final Chunks ===\n", prompts[2])
        assertTrue(response.retrievedChunks.isEmpty())
        assertTrue(response.retrievedTriples.isEmpty())
    }

    @Test
    fun `CLI final answer prompt uses the original question and merged follow-up evidence`() {
        val root = createRootDir()
        val config = createTestConfig(root)
        config.overrideConfig(
            mapOf(
                "triggers" to mapOf("mode" to "agent"),
                "embeddings" to mapOf("provider" to "hash"),
                "retrieval" to mapOf("top_k_filter" to 1, "agent" to mapOf("max_steps" to 2)),
                "prompts" to
                    mapOf(
                        "decomposition" to mapOf("general" to "DECOMPOSE::{question}"),
                        "retrieval" to mapOf("general" to "QUESTION {question}\n{context}\nEND {{literal}}"),
                    ),
            ),
        )
        assertEquals(1, config.retrieval.topKFilter)
        val graph = root.resolve("output/graphs/demo_new.json")
        graph.parent.createDirectories()
        Files.writeString(graph, "[]")
        val chunks = root.resolve("output/chunks/demo.txt")
        chunks.parent.createDirectories()
        Files.writeString(chunks, "id: a\tChunk: alpha evidence {question}\nid: b\tChunk: beta evidence {context}\n")

        val prompts = mutableListOf<String>()
        var steps = 0
        val service =
            QuestionAnsweringService(
                config = config,
                rootDir = root,
                ircotPromptSource = IrcotPromptSource.MAIN,
                llmClient =
                    object : LlmClient {
                        override fun complete(prompt: String): String =
                            when {
                                prompt.startsWith("DECOMPOSE::") -> {
                                    """{"sub_questions":[{"sub-question":"alpha"}]}"""
                                }

                                prompt.contains("Previous Thoughts:") -> {
                                    if (++steps == 1) "The new query is: beta" else "So the answer is: interim"
                                }

                                else -> {
                                    prompts.add(prompt)
                                    if (prompt.contains("=== Final Triples ===")) "Final answer" else "Initial answer"
                                }
                            }
                    },
            )

        val response = runBlocking { service.answerQuestion("demo", "Original {question}") }

        assertEquals(2, steps)
        assertEquals(
            listOf(
                "QUESTION Original {question}\n=== Triples ===\n\n=== Chunks ===\nalpha evidence {question}\nEND {literal}",
                "QUESTION Original {question}\n=== Final Triples ===\n\n=== Final Chunks ===\n" +
                    "alpha evidence {question}\nbeta evidence {context}\nEND {literal}",
            ),
            prompts,
        )
        assertEquals("Final answer", response.answer)
    }

    @Test
    fun `missing hits preserve known evidence and later content replaces placeholders`() {
        val evidence = linkedMapOf<String, String>()
        val firstIds = listOf("first", "empty", "missing")
        mergeChunkEvidence(evidence, firstIds, readChunkEvidence(firstIds, listOf("Original", "")))
        assertEquals(
            linkedMapOf("first" to "Original", "empty" to "", "missing" to "[Missing content for chunk missing]"),
            evidence,
        )

        val nextIds = listOf("missing", "first")
        mergeChunkEvidence(evidence, nextIds, readChunkEvidence(nextIds, mapOf("missing" to "{later}", "unrequested" to "ignore")))
        assertEquals(listOf("first", "empty", "missing"), evidence.keys.toList())
        assertEquals(listOf("Original", "", "{later}"), evidence.values.toList())
    }

    @Test
    fun `CLI keeps up to twenty triples before applying the keyword budget`() {
        val triples = (1..20).map { "Evidence $it" }
        assertEquals(triples, rerankCliEvidence(triples, "Paris", 3, rerankAbove = 20) { it })

        val longer = triples + "Paris"
        assertEquals(
            listOf("Paris", "Evidence 1", "Evidence 2"),
            rerankCliEvidence(longer, "Paris", 3, rerankAbove = 20) { it },
        )
    }

    @Test
    fun `CLI chunk scoring uses distinct whitespace separated keywords and keeps IDs attached`() {
        val chunks = linkedMapOf("bare" to "Paris place", "punctuation" to "Paris? place", "tie" to "place")
        val selected = rerankCliEvidence(chunks.entries.toList(), "PARIS? paris?\u00A0place", 2) { it.value }

        assertEquals(listOf("punctuation", "bare"), selected.map { it.key })
        assertEquals(listOf("Paris? place", "Paris place"), selected.map { it.value })
    }

    @Test
    fun `answer question returns triples chunks and qa response fields`() {
        val root = createRootDir()
        val config = createTestConfig(root)

        writeCorpus(
            root = root,
            datasetName = "qa_ds",
            documents =
                listOf(
                    mapOf(
                        "title" to "FC Barcelona",
                        "text" to "Lionel Messi played for FC Barcelona and won many titles.",
                    ),
                ),
        )

        val constructionService = GraphConstructionService(config = config, rootDir = root, llmClient = emptyExtractionClient)
        constructionService.constructGraph("qa_ds")

        val qaService =
            QuestionAnsweringService(
                config = config,
                rootDir = root,
                llmClient = createMockLlmClient(),
            )
        val callbackStages = mutableListOf<String>()
        val response =
            runBlocking {
                qaService.answerQuestion(
                    "qa_ds",
                    "Who played for FC Barcelona?",
                    onQaUpdate = { update -> callbackStages.add(update.stage) },
                )
            }

        assertTrue(response.answer.isNotBlank())
        assertTrue(response.subQuestions.isNotEmpty())
        assertTrue(response.reasoningSteps.isNotEmpty())
        assertTrue(response.retrievedTriples.all { triple -> triple.isNotBlank() })
        assertTrue(response.retrievedChunks.isNotEmpty())
        assertTrue(response.visualizationData["subqueries"] != null)
        assertTrue(response.visualizationData["knowledge_graph"] != null)
        assertTrue(response.visualizationData["reasoning_flow"] != null)
        assertTrue(response.visualizationData["retrieval_details"]?.jsonObject != null)
        assertTrue(response.reasoningSteps.any { it.type == "ircot_step" })
        assertTrue("decompose" in callbackStages)
        assertTrue("sub_question" in callbackStages)
        assertTrue("ircot_start" in callbackStages)
        assertTrue("ircot" in callbackStages)
    }

    @Test
    fun `answer question falls back to demo graph when dataset graph missing`() {
        val root = createRootDir()
        val config = createTestConfig(root)

        root.resolve("data/demo").createDirectories()
        mapper.writerWithDefaultPrettyPrinter().writeValue(
            root.resolve("data/demo/demo_corpus.json").toFile(),
            listOf(
                mapOf(
                    "title" to "Demo Title",
                    "text" to "Demo graph fallback content about a sample entity.",
                ),
            ),
        )

        val constructionService = GraphConstructionService(config = config, rootDir = root, llmClient = emptyExtractionClient)
        constructionService.constructGraph("demo")

        assertTrue(root.resolve("output/graphs/demo_new.json").exists())

        val qaService =
            QuestionAnsweringService(
                config = config,
                rootDir = root,
                llmClient = createMockLlmClient(),
            )
        val response =
            runBlocking {
                qaService.answerQuestion("missing_ds", "What does demo mention?")
            }

        assertTrue(response.answer.isNotBlank())
        assertEquals("demo", response.evidenceDataset)
    }

    @Test
    fun `answer question supports multi-subquestion decomposition and subquestion reasoning steps`() {
        val root = createRootDir()
        val config = createTestConfig(root)

        writeCorpus(
            root = root,
            datasetName = "multi_ds",
            documents =
                listOf(
                    mapOf(
                        "title" to "Project Alpha",
                        "text" to "Alice leads Project Alpha. Project Alpha is based in Tokyo.",
                    ),
                ),
        )

        val constructionService = GraphConstructionService(config = config, rootDir = root, llmClient = emptyExtractionClient)
        constructionService.constructGraph("multi_ds")

        val qaService =
            QuestionAnsweringService(
                config = config,
                rootDir = root,
                llmClient = createMockLlmClient(),
            )
        val updates = mutableListOf<QaStageUpdate>()
        val response =
            runBlocking {
                qaService.answerQuestion(
                    "multi_ds",
                    "Who leads Project Alpha and where is Project Alpha based?",
                    onQaUpdate = { update -> updates.add(update) },
                )
            }

        assertTrue(response.subQuestions.size >= 2)
        val subQuestionSteps = response.reasoningSteps.filter { it.type == "sub_question" }
        assertTrue(subQuestionSteps.size >= 2)
        assertTrue(subQuestionSteps.all { step -> step.question.isNotBlank() })

        val decomposeUpdate = updates.firstOrNull { update -> update.stage == "decompose" }
        assertNotNull(decomposeUpdate)
        assertTrue(decomposeUpdate.payload["parallel_subquestions"] == true)
    }

    @Test
    fun `answer question uses injected llm client output when available`() {
        val root = createRootDir()
        val config = createTestConfig(root)
        config.overrideConfig(
            mapOf(
                "triggers" to mapOf("mode" to "noagent"),
            ),
        )

        writeCorpus(
            root = root,
            datasetName = "llm_ds",
            documents =
                listOf(
                    mapOf(
                        "title" to "Project Alpha",
                        "text" to "Alice leads Project Alpha.",
                    ),
                ),
        )

        val constructionService = GraphConstructionService(config = config, rootDir = root, llmClient = emptyExtractionClient)
        constructionService.constructGraph("llm_ds")

        val qaService =
            QuestionAnsweringService(
                config = config,
                rootDir = root,
                llmClient =
                    object : LlmClient {
                        override fun complete(prompt: String): String = "LLM injected answer"
                    },
            )

        val response =
            runBlocking {
                qaService.answerQuestion(
                    "llm_ds",
                    "Who leads Project Alpha?",
                )
            }

        assertTrue(response.answer == "LLM injected answer")
    }

    @Test
    fun `answer question preserves initial answer when ircot response has no new-query marker`() {
        val root = createRootDir()
        val config = createTestConfig(root)

        writeCorpus(
            root = root,
            datasetName = "ircot_fallback_ds",
            documents =
                listOf(
                    mapOf(
                        "title" to "Project Alpha",
                        "text" to "Alice leads Project Alpha.",
                    ),
                ),
        )

        val constructionService = GraphConstructionService(config = config, rootDir = root, llmClient = emptyExtractionClient)
        constructionService.constructGraph("ircot_fallback_ds")

        var retrievalPromptCalls = 0
        val qaService =
            QuestionAnsweringService(
                config = config,
                rootDir = root,
                llmClient =
                    object : LlmClient {
                        override fun complete(prompt: String): String =
                            when {
                                prompt.contains("decomposition", ignoreCase = true) || prompt.contains("decompose", ignoreCase = true) -> {
                                    """
                                    {
                                      "sub_questions": [{"sub-question": "Who leads Project Alpha?"}],
                                      "involved_types": {"nodes": [], "relations": [], "attributes": []}
                                    }
                                    """.trimIndent()
                                }

                                prompt.contains("ircot", ignoreCase = true) || prompt.contains("Previous Thoughts") -> {
                                    "IRCoT step results. I don't have a new query."
                                }

                                else -> {
                                    retrievalPromptCalls += 1
                                    if (retrievalPromptCalls == 1) {
                                        "Seed answer from initial context."
                                    } else {
                                        "A second answer would overwrite Tokyo"
                                    }
                                }
                            }
                    },
            )

        val response =
            runBlocking {
                qaService.answerQuestion(
                    "ircot_fallback_ds",
                    "Who leads Project Alpha?",
                )
            }

        assertTrue(response.answer == "Seed answer from initial context.")
        assertTrue(response.reasoningSteps.count { it.type == "ircot_step" } == 1)
    }

    @Test
    fun `answer question extracts multiline final-answer marker before new-query text`() {
        val root = createRootDir()
        val config = createTestConfig(root)

        writeCorpus(
            root = root,
            datasetName = "ircot_marker_ds",
            documents =
                listOf(
                    mapOf(
                        "title" to "Project Alpha",
                        "text" to "Project Alpha is based in Tokyo.",
                    ),
                ),
        )

        val constructionService = GraphConstructionService(config = config, rootDir = root, llmClient = emptyExtractionClient)
        constructionService.constructGraph("ircot_marker_ds")

        var retrievalPromptCalls = 0
        val qaService =
            QuestionAnsweringService(
                config = config,
                rootDir = root,
                llmClient =
                    object : LlmClient {
                        override fun complete(prompt: String): String =
                            when {
                                prompt.contains("decomposition", ignoreCase = true) || prompt.contains("decompose", ignoreCase = true) -> {
                                    """
                                    {
                                      "sub_questions": [{"sub-question": "Where is Project Alpha based?"}],
                                      "involved_types": {"nodes": [], "relations": [], "attributes": []}
                                    }
                                    """.trimIndent()
                                }

                                prompt.contains("Previous Thoughts") -> {
                                    """
                                    Reasoning trace:
                                    So the answer is:
                                    Tokyo
                                    The new query is:
                                    Who leads Project Alpha?
                                    """.trimIndent()
                                }

                                else -> {
                                    retrievalPromptCalls += 1
                                    if (retrievalPromptCalls == 1) {
                                        "Initial fallback answer"
                                    } else {
                                        ""
                                    }
                                }
                            }
                    },
            )

        val response =
            runBlocking {
                qaService.answerQuestion(
                    "ircot_marker_ds",
                    "Where is Project Alpha based?",
                )
            }

        assertEquals("Tokyo", response.answer)
        assertEquals(1, retrievalPromptCalls)
        assertEquals(1, response.reasoningSteps.count { it.type == "ircot_step" })
    }

    @Test
    fun `answer question continues ircot when new-query marker is present and different`() {
        val root = createRootDir()
        val config = createTestConfig(root)

        writeCorpus(
            root = root,
            datasetName = "ircot_iterative_ds",
            documents =
                listOf(
                    mapOf(
                        "title" to "Project Alpha",
                        "text" to "Project Alpha is based in Tokyo and led by Alice.",
                    ),
                ),
        )

        val constructionService = GraphConstructionService(config = config, rootDir = root, llmClient = emptyExtractionClient)
        constructionService.constructGraph("ircot_iterative_ds")

        var retrievalPromptCalls = 0
        var ircotCalls = 0
        val ircotPrompts = mutableListOf<String>()
        val qaService =
            QuestionAnsweringService(
                config = config,
                rootDir = root,
                llmClient =
                    object : LlmClient {
                        override fun complete(prompt: String): String =
                            when {
                                prompt.contains("decomposition", ignoreCase = true) || prompt.contains("decompose", ignoreCase = true) -> {
                                    """
                                    {
                                      "sub_questions": [{"sub-question": "Who leads Project Alpha?"}],
                                      "involved_types": {"nodes": [], "relations": [], "attributes": []}
                                    }
                                    """.trimIndent()
                                }

                                prompt.contains("Previous Thoughts") -> {
                                    ircotCalls += 1
                                    ircotPrompts.add(prompt)
                                    if (ircotCalls == 1) {
                                        """
                                        Need one more hop.
                                        The new query is:
                                        Where is Project Alpha based?
                                        """.trimIndent()
                                    } else {
                                        "So the answer is: Tokyo"
                                    }
                                }

                                else -> {
                                    retrievalPromptCalls += 1
                                    if (retrievalPromptCalls == 1) {
                                        "Initial fallback answer"
                                    } else {
                                        ""
                                    }
                                }
                            }
                    },
            )

        val response =
            runBlocking {
                qaService.answerQuestion(
                    "ircot_iterative_ds",
                    "Who leads Project Alpha?",
                )
            }

        assertEquals("Tokyo", response.answer)
        assertTrue(ircotCalls >= 2)
        assertEquals(2, response.reasoningSteps.count { it.type == "ircot_step" })
        assertTrue(ircotPrompts[0].contains("Current Iteration Query: Who leads Project Alpha?"))
        assertTrue(ircotPrompts[1].contains("Current Iteration Query: Where is Project Alpha based?"))
        assertTrue(ircotPrompts[1].contains("The new query is:\nWhere is Project Alpha based?"))
        assertTrue(ircotPrompts[1].contains("[Chunk 1]"))
    }

    @Test
    fun `answer question terminates ircot on repeated query after normalization`() {
        val root = createRootDir()
        val config = createTestConfig(root)

        writeCorpus(
            root = root,
            datasetName = "ircot_repeat_query_ds",
            documents =
                listOf(
                    mapOf(
                        "title" to "Project Alpha",
                        "text" to "Alice leads Project Alpha.",
                    ),
                ),
        )

        val constructionService = GraphConstructionService(config = config, rootDir = root, llmClient = emptyExtractionClient)
        constructionService.constructGraph("ircot_repeat_query_ds")

        var retrievalPromptCalls = 0
        var ircotCalls = 0
        val qaService =
            QuestionAnsweringService(
                config = config,
                rootDir = root,
                llmClient =
                    object : LlmClient {
                        override fun complete(prompt: String): String =
                            when {
                                prompt.contains("decomposition", ignoreCase = true) || prompt.contains("decompose", ignoreCase = true) -> {
                                    """
                                    {
                                      "sub_questions": [{"sub-question": "Who leads Project Alpha?"}],
                                      "involved_types": {"nodes": [], "relations": [], "attributes": []}
                                    }
                                    """.trimIndent()
                                }

                                prompt.contains("Previous Thoughts") -> {
                                    ircotCalls += 1
                                    "The new query is: who leads project alpha?   "
                                }

                                else -> {
                                    retrievalPromptCalls += 1
                                    if (retrievalPromptCalls == 1) {
                                        "Seed answer from initial context."
                                    } else {
                                        ""
                                    }
                                }
                            }
                    },
            )

        val response =
            runBlocking {
                qaService.answerQuestion(
                    "ircot_repeat_query_ds",
                    "Who leads Project Alpha?",
                )
            }

        assertEquals("Seed answer from initial context.", response.answer)
        assertEquals(1, ircotCalls)
        assertEquals(1, response.reasoningSteps.count { it.type == "ircot_step" })
    }

    @Test
    fun `answer question throws when no graph artifacts exist`() {
        val root = createRootDir()
        val config = createTestConfig(root)
        val qaService =
            QuestionAnsweringService(
                config = config,
                rootDir = root,
                llmClient = createMockLlmClient(),
            )

        assertFailsWith<GraphArtifactNotFoundException> {
            runBlocking {
                qaService.answerQuestion("absent_ds", "Any question")
            }
        }
    }

    private fun createMockLlmClient(): LlmClient =
        object : LlmClient {
            override fun complete(prompt: String): String =
                when {
                    prompt.contains("decomposition", ignoreCase = true) ||
                        prompt.contains("decompose", ignoreCase = true) -> {
                        """
                        {
                          "sub_questions": [
                            {"sub-question": "Sub-question 1"},
                            {"sub-question": "Sub-question 2"}
                          ]
                        }
                        """.trimIndent()
                    }

                    prompt.contains("thought") || prompt.contains("step") -> {
                        "Step reasoning details with thought process."
                    }

                    else -> {
                        "Mocked deterministic answer."
                    }
                }
        }

    private fun createTestConfig(root: Path): ConfigManager {
        val config = ConfigManager("config/base_config.json")
        config.overrideConfig(
            mapOf(
                "construction" to
                    mapOf(
                        "chunk_size" to 64,
                        "overlap" to 16,
                        "datasets_no_chunk" to emptyList<String>(),
                    ),
                "output" to
                    mapOf(
                        "base_dir" to root.resolve("output").toString(),
                        "graphs_dir" to root.resolve("output/graphs").toString(),
                        "chunks_dir" to root.resolve("output/chunks").toString(),
                        "logs_dir" to root.resolve("output/logs").toString(),
                    ),
                "retrieval" to
                    mapOf(
                        "cache_dir" to root.resolve("retriever/faiss_cache_new").toString(),
                    ),
            ),
        )
        return config
    }

    private fun writeCorpus(
        root: Path,
        datasetName: String,
        documents: List<Map<String, String>>,
    ) {
        val corpusDir = root.resolve("data/uploaded/$datasetName")
        corpusDir.createDirectories()
        mapper.writerWithDefaultPrettyPrinter().writeValue(corpusDir.resolve("corpus.json").toFile(), documents)
    }

    private fun createRootDir(): Path = Files.createTempDirectory("youtu-graphrag-question-answering-test")
}
