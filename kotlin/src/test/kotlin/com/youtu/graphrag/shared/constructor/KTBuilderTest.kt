package com.youtu.graphrag.shared.constructor

import com.fasterxml.jackson.databind.ObjectMapper
import com.fasterxml.jackson.module.kotlin.registerKotlinModule
import com.youtu.graphrag.shared.config.ConfigManager
import com.youtu.graphrag.shared.llm.LlmClient
import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.io.path.createDirectories
import kotlin.io.path.exists
import kotlin.io.path.pathString
import kotlin.io.path.readText
import kotlin.io.path.writeText
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class KTBuilderTest {
    private val mapper = ObjectMapper().registerKotlinModule()

    @Test
    fun `failed extraction preserves published graph and chunks`() {
        val root = Files.createTempDirectory("graphrag-failed-extraction")
        val corpus = root.resolve("corpus.json").also { it.writeText("""["An existing corpus"]""") }
        val config = createTestConfig(root, "noagent")
        val graph =
            root.resolve("output/graphs/demo_new.json").also {
                it.parent.createDirectories()
                it.writeText("old graph")
            }
        val chunks =
            root.resolve("output/chunks/demo.txt").also {
                it.parent.createDirectories()
                it.writeText("old chunks")
            }
        var response: String? = null
        val builder =
            KTBuilder(
                datasetName = "demo",
                schemaPath = root.resolve("schema.json").pathString,
                mode = "noagent",
                config = config,
                rootDir = root,
                llmClient =
                    object : LlmClient {
                        override fun complete(prompt: String): String = response ?: error("provider unavailable")
                    },
            )

        for (failedResponse in listOf(null, "{", """{"triples":[""")) {
            response = failedResponse
            assertFailsWith<IllegalStateException> { builder.buildKnowledgeGraph(corpus.pathString) }
            assertEquals("old graph", graph.readText())
            assertEquals("old chunks", chunks.readText())
        }
    }

    @Test
    fun `triples survive missing optional extraction fields`() {
        val root = Files.createTempDirectory("youtu-graphrag-ktbuilder-partial")
        val schemaPath = root.resolve("schema.json").also { it.writeText("{}") }
        val corpusPath = root.resolve("corpus.json")
        mapper.writeValue(corpusPath.toFile(), listOf(mapOf("text" to "Alice works at Acme.")))
        val builder =
            KTBuilder(
                datasetName = "partial",
                schemaPath = schemaPath.pathString,
                mode = "noagent",
                config = createTestConfig(root = root, mode = "noagent"),
                rootDir = root,
                llmClient =
                    object : LlmClient {
                        override fun complete(prompt: String): String = """{triples: [["Alice", "works_at", "Acme"]"""
                    },
            )

        val relationships = builder.buildKnowledgeGraph(corpusPath.pathString)
        val relation = relationships.single { it.relation == "works_at" }
        assertEquals("Alice", relation.startNode.properties["name"])
        assertEquals("Acme", relation.endNode.properties["name"])
    }

    @Test
    fun `graph retains a complete triple and drops a triple ending inside an entity name`() {
        val root = Files.createTempDirectory("graphrag-truncated-extraction")
        val corpus = root.resolve("corpus.json").also { it.writeText("""["Alice and Bob work at Acme."]""") }
        val builder =
            KTBuilder(
                datasetName = "demo",
                schemaPath = root.resolve("schema.json").pathString,
                mode = "noagent",
                config = createTestConfig(root, "noagent"),
                rootDir = root,
                llmClient =
                    object : LlmClient {
                        override fun complete(prompt: String): String = """{"triples":[["Alice","works_at","Acme"],["Bob","works_at","Ac"""
                    },
            )

        val relationship = builder.buildKnowledgeGraph(corpus.pathString).single { it.relation == "works_at" }
        assertEquals("Alice", relationship.startNode.properties["name"])
        assertEquals("Acme", relationship.endNode.properties["name"])
    }

    @Test
    fun `buildKnowledgeGraph maps llm extraction payload into graph relationships`() {
        val root = Files.createTempDirectory("youtu-graphrag-ktbuilder-extraction-test")
        val schemaPath = root.resolve("schemas/demo.json").also { it.parent.createDirectories() }
        val corpusPath = root.resolve("data/sample_corpus.json").also { it.parent.createDirectories() }

        schemaPath.writeText(
            """
            {
              "Nodes": ["person", "organization"],
              "Relations": ["works_at"],
              "Attributes": ["profession"]
            }
            """.trimIndent(),
        )
        mapper.writerWithDefaultPrettyPrinter().writeValue(
            corpusPath.toFile(),
            listOf(
                mapOf(
                    "title" to "Doc Alpha",
                    "text" to "Alice works at Acme.\nAlice leads platform\tengineering.",
                ),
            ),
        )

        val config = createTestConfig(root = root, mode = "noagent")
        var observedPrompt = ""
        val llmClient =
            object : LlmClient {
                override fun complete(prompt: String): String {
                    if (prompt.startsWith("Generate names and summaries")) return "[]"
                    observedPrompt = prompt
                    return """
                        {
                          "attributes": {
                            "Alice": ["profession: engineer"]
                          },
                          "triples": [
                            ["Alice", "works_at", "Acme"]
                          ],
                          "entity_types": {
                            "Alice": "person",
                            "Acme": "organization"
                          }
                        }
                        """.trimIndent()
                }
            }

        val builder =
            KTBuilder(
                datasetName = "sample_ds",
                schemaPath = schemaPath.pathString,
                mode = "noagent",
                config = config,
                rootDir = root,
                llmClient = llmClient,
            )

        val relationships = builder.buildKnowledgeGraph(corpusPath.pathString)

        assertTrue(
            relationships.any { relationship ->
                relationship.relation == "has_attribute" &&
                    relationship.startNode.properties["name"] == "Alice" &&
                    relationship.endNode.properties["name"] == "profession: engineer"
            },
        )
        assertTrue(
            relationships.any { relationship ->
                relationship.relation == "works_at" &&
                    relationship.startNode.properties["name"] == "Alice" &&
                    relationship.endNode.properties["name"] == "Acme"
            },
        )
        assertTrue(
            relationships.any { relationship ->
                relationship.startNode.properties["name"] == "Alice" &&
                    relationship.startNode.properties["schema_type"] == "person"
            },
        )

        val chunksPath = root.resolve("output/chunks/sample_ds.txt")
        assertTrue(chunksPath.exists())
        val chunksText = chunksPath.readText()
        assertTrue(chunksText.contains("\\n"))
        assertTrue(chunksText.contains("\\t"))

        assertTrue(observedPrompt.contains("\"Nodes\""))
        assertTrue(observedPrompt.contains("Alice works at Acme"))
    }

    @Test
    fun `agent mode applies new_schema_types to schema file`() {
        val root = Files.createTempDirectory("youtu-graphrag-ktbuilder-schema-evolution-test")
        val schemaPath = root.resolve("schemas/demo.json").also { it.parent.createDirectories() }
        val corpusPath = root.resolve("data/agent_corpus.json").also { it.parent.createDirectories() }

        schemaPath.writeText(
            """
            {
              "Nodes": ["person"],
              "Relations": ["related_to"],
              "Attributes": ["name"]
            }
            """.trimIndent(),
        )
        mapper.writerWithDefaultPrettyPrinter().writeValue(
            corpusPath.toFile(),
            listOf(
                mapOf(
                    "title" to "Doc Beta",
                    "text" to "Alice discovered Relic X in Site Y.",
                ),
            ),
        )

        val config = createTestConfig(root = root, mode = "agent")
        val llmClient =
            object : LlmClient {
                override fun complete(prompt: String): String =
                    """
                    {
                      "attributes": {
                        "Relic X": ["material: obsidian"]
                      },
                      "triples": [
                        ["Alice", "discovered_in", "Site Y"]
                      ],
                      "entity_types": {
                        "Alice": "person",
                        "Relic X": "artifact",
                        "Site Y": "location"
                      },
                      "new_schema_types": {
                        "nodes": ["artifact", "location"],
                        "relations": ["discovered_in"],
                        "attributes": ["material"]
                      }
                    }
                    """.trimIndent()
            }

        val builder =
            KTBuilder(
                datasetName = "agent_ds",
                schemaPath = schemaPath.pathString,
                mode = "agent",
                config = config,
                rootDir = root,
                llmClient = llmClient,
            )

        val relationships = builder.buildKnowledgeGraph(corpusPath.pathString)
        assertTrue(relationships.any { relationship -> relationship.relation == "discovered_in" })

        val evolvedSchema = mapper.readTree(schemaPath.toFile())
        val nodes = evolvedSchema.path("Nodes").map { value -> value.asText() }
        val relations = evolvedSchema.path("Relations").map { value -> value.asText() }
        val attributes = evolvedSchema.path("Attributes").map { value -> value.asText() }

        assertTrue("artifact" in nodes)
        assertTrue("location" in nodes)
        assertTrue("discovered_in" in relations)
        assertTrue("material" in attributes)
    }

    @Test
    fun `construction prompt uses the general prompt for anony_chs`() {
        val root = Files.createTempDirectory("youtu-graphrag-ktbuilder-prompt-alias-test")
        val schemaPath = root.resolve("schemas/demo.json").also { it.parent.createDirectories() }
        val corpusPath = root.resolve("data/novel_corpus.json").also { it.parent.createDirectories() }

        schemaPath.writeText("""{"Nodes":["person"],"Relations":[],"Attributes":[]}""")
        mapper.writerWithDefaultPrettyPrinter().writeValue(
            corpusPath.toFile(),
            listOf(
                mapOf(
                    "title" to "Novel",
                    "text" to "PERSON#1 met PERSON#2.",
                ),
            ),
        )

        val config =
            createTestConfig(
                root = root,
                mode = "noagent",
                extraOverrides =
                    mapOf(
                        "prompts" to
                            mapOf(
                                "construction" to
                                    mapOf(
                                        "general" to "GENERAL::{chunk}",
                                        "novel" to "NOVEL::{chunk}",
                                    ),
                            ),
                    ),
            )

        var observedPrompt = ""
        val llmClient =
            object : LlmClient {
                override fun complete(prompt: String): String {
                    observedPrompt = prompt
                    return "{}"
                }
            }

        val builder =
            KTBuilder(
                datasetName = "anony_chs",
                schemaPath = schemaPath.pathString,
                mode = "noagent",
                config = config,
                rootDir = root,
                llmClient = llmClient,
            )

        val relationships = builder.buildKnowledgeGraph(corpusPath.pathString)
        assertTrue(relationships.isEmpty())
        assertTrue(observedPrompt.startsWith("GENERAL::"))
    }

    @Test
    fun `construction prompt uses the general agent prompt for anony_eng`() {
        val root = Files.createTempDirectory("youtu-graphrag-ktbuilder-prompt-alias-agent-test")
        val schemaPath = root.resolve("schemas/demo.json").also { it.parent.createDirectories() }
        val corpusPath = root.resolve("data/novel_eng_corpus.json").also { it.parent.createDirectories() }

        schemaPath.writeText("""{"Nodes":["person"],"Relations":[],"Attributes":[]}""")
        mapper.writerWithDefaultPrettyPrinter().writeValue(
            corpusPath.toFile(),
            listOf(
                mapOf(
                    "title" to "NovelEng",
                    "text" to "PERSON#1 met PERSON#2.",
                ),
            ),
        )

        val config =
            createTestConfig(
                root = root,
                mode = "agent",
                extraOverrides =
                    mapOf(
                        "prompts" to
                            mapOf(
                                "construction" to
                                    mapOf(
                                        "general_agent" to "GENERAL_AGENT::{chunk}",
                                        "novel_eng_agent" to "NOVEL_ENG_AGENT::{chunk}",
                                    ),
                            ),
                    ),
            )

        var observedPrompt = ""
        val llmClient =
            object : LlmClient {
                override fun complete(prompt: String): String {
                    observedPrompt = prompt
                    return "{}"
                }
            }

        val builder =
            KTBuilder(
                datasetName = "anony_eng",
                schemaPath = schemaPath.pathString,
                mode = "agent",
                config = config,
                rootDir = root,
                llmClient = llmClient,
            )

        builder.buildKnowledgeGraph(corpusPath.pathString)
        assertTrue(observedPrompt.startsWith("GENERAL_AGENT::"))
    }

    @Test
    fun `buildKnowledgeGraph emits treecomm community and keyword artifacts`() {
        val root = Files.createTempDirectory("youtu-graphrag-ktbuilder-treecomm-test")
        val schemaPath = root.resolve("schemas/demo.json").also { it.parent.createDirectories() }
        val corpusPath = root.resolve("data/treecomm_corpus.json").also { it.parent.createDirectories() }

        schemaPath.writeText(
            """{"Nodes":["person","organization","location"],"Relations":["works_at","located_in"],"Attributes":["name"]}""",
        )
        mapper.writerWithDefaultPrettyPrinter().writeValue(
            corpusPath.toFile(),
            listOf(
                mapOf(
                    "title" to "Doc Tree",
                    "text" to "Alice works at Acme in Tokyo.",
                ),
            ),
        )

        val config =
            createTestConfig(
                root = root,
                mode = "noagent",
                extraOverrides =
                    mapOf(
                        "construction" to
                            mapOf(
                                "mode" to "noagent",
                                "chunk_size" to 4096,
                                "overlap" to 128,
                                "min_tail_tokens" to 32,
                                "datasets_no_chunk" to emptyList<String>(),
                                "tree_comm" to
                                    mapOf(
                                        "enable_fast_mode" to false,
                                        "max_total_communities" to 1,
                                        "enable_summary" to true,
                                        "merge_threshold" to 0.4,
                                        "max_iterations" to 6,
                                        "summary_max_words" to 20,
                                    ),
                            ),
                    ),
            )
        assertEquals(false, config.treeComm.enableFastMode)
        assertEquals(1, config.treeComm.maxTotalCommunities)
        assertEquals(true, config.treeComm.enableSummary)
        assertEquals(0.4, config.treeComm.mergeThreshold)
        assertEquals(6, config.treeComm.maxIterations)
        assertEquals(20, config.treeComm.summaryMaxWords)
        val llmClient =
            object : LlmClient {
                override fun complete(prompt: String): String {
                    if (prompt.startsWith("Generate names and summaries")) {
                        return """[{"id":"0","name":"Alice and Acme","summary":"Community centered on Alice"}]"""
                    }
                    return """
                        {
                          "attributes": {},
                          "triples": [
                            ["Alice", "works_at", "Acme"],
                            ["Acme", "located_in", "Tokyo"]
                          ],
                          "entity_types": {
                            "Alice": "person",
                            "Acme": "organization",
                            "Tokyo": "location"
                          }
                        }
                        """.trimIndent()
                }
            }

        val builder =
            KTBuilder(
                datasetName = "treecomm_ds",
                schemaPath = schemaPath.pathString,
                mode = "noagent",
                config = config,
                rootDir = root,
                llmClient = llmClient,
            )

        val relationships = builder.buildKnowledgeGraph(corpusPath.pathString)

        assertTrue(relationships.any { relationship -> relationship.relation == "member_of" })
        assertTrue(relationships.any { relationship -> relationship.relation == "represented_by" })
        assertTrue(relationships.any { relationship -> relationship.relation == "kw_filter_by" })
        assertTrue(relationships.any { relationship -> relationship.relation == "keyword_of" })

        val communityNode =
            relationships
                .firstOrNull { relationship -> relationship.relation == "member_of" }
                ?.endNode
        assertEquals("community", communityNode?.label)
        assertEquals("Alice and Acme", communityNode?.properties?.get("name"))
        val description =
            communityNode
                ?.properties
                ?.get("description")
                ?.toString()
                .orEmpty()
        assertTrue(description.startsWith("Community centered on"))
        val members = communityNode?.properties?.get("members") as? List<*>
        assertTrue(members != null)
        assertTrue(members.contains("Alice"))
        assertEquals(2, members.count { it == "Acme" })

        val graphPath = root.resolve("output/graphs/treecomm_ds_new.json")
        assertTrue(graphPath.exists())
        val graphText = graphPath.readText()
        assertTrue("\"member_of\"" in graphText)
        assertTrue("\"keyword_of\"" in graphText)
    }

    @Test
    fun `empty extraction does not skip the next document`() {
        val root = Files.createTempDirectory("youtu-graphrag-ktbuilder-empty-extraction")
        val corpus = root.resolve("corpus.json")
        corpus.writeText("""[{"text":"First document."},{"title":"Second document"}]""")
        val prompts = mutableListOf<String>()
        val builder =
            KTBuilder(
                datasetName = "demo",
                schemaPath = root.resolve("schema.json").pathString,
                mode = "noagent",
                config =
                    createTestConfig(root, "noagent").apply {
                        overrideConfig(mapOf("construction" to mapOf("max_workers" to 1)))
                    },
                rootDir = root,
                llmClient =
                    object : LlmClient {
                        override fun complete(prompt: String): String {
                            if (prompt.startsWith("Generate names and summaries")) return "[]"
                            prompts.add(prompt)
                            return if (prompts.size == 1) "" else """{"triples":[["Alice","leads","Project Alpha"]]}"""
                        }
                    },
            )

        val relationships = builder.buildKnowledgeGraph(corpus.pathString)

        assertEquals(2, prompts.size)
        assertTrue(prompts[1].contains("Second document"))
        assertTrue(relationships.any { it.relation == "leads" })
    }

    @Test
    fun `agent applies schema updates before extracting the next document`() {
        val root = Files.createTempDirectory("ktbuilder-schema-workers")
        val schema = root.resolve("schema.json").also { it.writeText("""{"Nodes":["existing"]}""") }
        val corpus = root.resolve("corpus.json").also { it.writeText("""["First input","Second input"]""") }
        val builder =
            KTBuilder(
                datasetName = "demo",
                schemaPath = schema.pathString,
                mode = "agent",
                config =
                    createTestConfig(root, "agent").apply {
                        overrideConfig(mapOf("construction" to mapOf("max_workers" to 2)))
                    },
                rootDir = root,
                llmClient =
                    object : LlmClient {
                        override fun complete(prompt: String): String {
                            val type = if ("First input" in prompt) "first" else "second"
                            if (type == "second") assertTrue(prompt.contains("\"first\""))
                            return """{"new_schema_types":{"nodes":["$type"]}}"""
                        }
                    },
            )

        builder.buildKnowledgeGraph(corpus.pathString)

        val nodes =
            mapper
                .readTree(schema.toFile())
                .path("Nodes")
                .map { it.asText() }
                .toSet()
        assertEquals(setOf("existing", "first", "second"), nodes)
        assertEquals(listOf("existing", "first", "second"), mapper.readTree(schema.toFile()).path("Nodes").map { it.asText() })
        val chunks = root.resolve("output/chunks/demo.txt").readText()
        assertTrue(chunks.contains("\tChunk: First input\n"))
        assertTrue(chunks.contains("\tChunk: Second input\n"))
    }

    @Test
    fun `later document completion does not change first corpus provenance`() {
        val root = Files.createTempDirectory("ktbuilder-input-order")
        val corpus = root.resolve("corpus.json").also { it.writeText("""["First input","Second input"]""") }
        val schema = root.resolve("schema.json")
        val config =
            createTestConfig(root, "noagent").apply {
                overrideConfig(mapOf("construction" to mapOf("max_workers" to 2, "tree_comm" to mapOf("enable_summary" to false))))
            }
        val secondCompleted = CountDownLatch(1)
        val graph =
            KTBuilder(
                datasetName = "demo",
                schemaPath = schema.pathString,
                mode = "noagent",
                config = config,
                rootDir = root,
                llmClient =
                    object : LlmClient {
                        override fun complete(prompt: String): String =
                            if ("First input" in prompt) {
                                check(secondCompleted.await(5, TimeUnit.SECONDS))
                                """{"triples":[["Alice","leads","Acme"]]}"""
                            } else {
                                """{"triples":[["Alice","visits","Tokyo"]]}"""
                            }
                    },
            ).apply {
                extractionExecutorFactory = { workers ->
                    object : java.util.concurrent.ThreadPoolExecutor(
                        workers,
                        workers,
                        0L,
                        TimeUnit.MILLISECONDS,
                        java.util.concurrent.LinkedBlockingQueue(),
                    ) {
                        override fun afterExecute(
                            task: Runnable,
                            error: Throwable?,
                        ) {
                            super.afterExecute(task, error)
                            secondCompleted.countDown()
                        }
                    }
                }
            }.buildKnowledgeGraph(corpus.pathString)

        val lines =
            root
                .resolve("output/chunks/demo.txt")
                .readText()
                .lineSequence()
                .filter { it.isNotEmpty() }
                .toList()
        val firstId = lines.first().substringAfter("id: ").substringBefore('\t')
        assertEquals(firstId, graph.single { it.relation == "visits" }.startNode.properties["chunk id"])
        assertTrue(lines.first().endsWith("First input"))
        assertTrue(lines.last().endsWith("Second input"))
    }

    @Test
    fun `entity staging and deduplication follow the constructor mode`() {
        val root = Files.createTempDirectory("ktbuilder-entity-staging")
        val corpus = root.resolve("corpus.json").also { it.writeText("""[{"text":"Alice leads Acme."},]""") }
        val extraction =
            """
            {
              "attributes":{"Alice":["role: author"]},
              "triples":[["Alice","leads","Acme"],["Alice","leads","Acme"]],
              "entity_types":{"Alice":"person","Acme":"organization"}
            }
            """.trimIndent()
        for (mode in listOf("agent", "noagent")) {
            val graph =
                KTBuilder(
                    datasetName = "demo",
                    schemaPath = root.resolve("schema.json").pathString,
                    mode = mode,
                    config = createTestConfig(root, mode),
                    rootDir = root,
                    llmClient =
                        object : LlmClient {
                            override fun complete(prompt: String): String =
                                if (prompt.startsWith("Generate names and summaries")) "[]" else extraction
                        },
                ).buildKnowledgeGraph(corpus.pathString)
            val attributes = graph.single { it.relation == "has_attribute" }
            val triples = graph.filter { it.relation == "leads" }
            if (mode == "agent") {
                assertEquals(1, triples.size)
                assertTrue(attributes.startNode === triples.single().startNode)
            } else {
                assertEquals(2, triples.size)
                assertTrue(triples.none { it.startNode === attributes.startNode })
                assertTrue(triples.first().startNode !== triples.last().startNode)
            }
        }
    }

    private fun createTestConfig(
        root: Path,
        mode: String,
        extraOverrides: Map<String, Any?> = emptyMap(),
    ): ConfigManager {
        val config = ConfigManager("config/base_config.json")

        val overrides =
            mutableMapOf<String, Any?>(
                "construction" to
                    mapOf(
                        "mode" to mode,
                        "chunk_size" to 4096,
                        "overlap" to 128,
                        "min_tail_tokens" to 32,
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
            )
        overrides.putAll(extraOverrides)

        config.overrideConfig(overrides)
        assertEquals(mode, config.construction.mode)
        return config
    }
}
