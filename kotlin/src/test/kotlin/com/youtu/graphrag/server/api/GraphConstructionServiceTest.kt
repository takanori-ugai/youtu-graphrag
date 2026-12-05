package com.youtu.graphrag.server.api

import com.fasterxml.jackson.databind.ObjectMapper
import com.fasterxml.jackson.module.kotlin.registerKotlinModule
import com.youtu.graphrag.shared.config.ConfigManager
import java.nio.file.Files
import java.nio.file.Path
import kotlin.io.path.createDirectories
import kotlin.io.path.exists
import kotlin.io.path.readText
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

class GraphConstructionServiceTest {
    private val emptyExtractionClient =
        object : com.youtu.graphrag.shared.llm.LlmClient {
            override fun complete(prompt: String): String = "{}"
        }

    private val mapper = ObjectMapper().registerKotlinModule()

    @Test
    fun `construct graph writes graph and chunk outputs`() {
        val root = createRootDir()
        val config = createTestConfig(root)
        writeCorpus(
            root = root,
            datasetName = "sample_ds",
            documents =
                listOf(
                    mapOf(
                        "title" to "Alpha Document",
                        "text" to "Alpha text contains relationships and entities for graph construction.",
                    ),
                ),
        )

        val service = GraphConstructionService(config = config, rootDir = root, llmClient = emptyExtractionClient)
        val result = service.constructGraph("sample_ds")

        assertTrue(result.success)
        assertEquals("Graph construction completed!", result.message)

        val graphPath = root.resolve("output/graphs/sample_ds_new.json")
        val chunksPath = root.resolve("output/chunks/sample_ds.txt")

        assertTrue(graphPath.exists())
        assertTrue(chunksPath.exists())
        assertTrue(chunksPath.readText().contains("id:"))

        val graphJson = mapper.readTree(graphPath.toFile())
        assertTrue(graphJson.isArray)
        graphJson.forEach { relation ->
            assertTrue(relation.has("startNode"), "Missing startNode")
            assertTrue(relation.has("relation"), "Missing relation")
            assertTrue(relation.has("endNode"), "Missing endNode")
        }
        assertNotNull(result.graphData["nodes"])
        assertNotNull(result.graphData["links"])
    }

    @Test
    fun `construct graph falls back to demo corpus when dataset corpus missing`() {
        val root = createRootDir()
        val config = createTestConfig(root)

        root.resolve("data/demo").createDirectories()
        mapper.writerWithDefaultPrettyPrinter().writeValue(
            root.resolve("data/demo/demo_corpus.json").toFile(),
            listOf(
                mapOf(
                    "title" to "Demo",
                    "text" to "This is fallback demo corpus content.",
                ),
            ),
        )

        val service = GraphConstructionService(config = config, rootDir = root, llmClient = emptyExtractionClient)
        val result = service.constructGraph("missing_dataset")

        assertTrue(result.success)
        assertTrue(root.resolve("output/graphs/missing_dataset_new.json").exists())
        assertTrue(root.resolve("output/chunks/missing_dataset.txt").exists())
    }

    @Test
    fun `construct graph clears stale cache files with dataset prefix`() {
        val root = createRootDir()
        val config = createTestConfig(root)

        writeCorpus(
            root = root,
            datasetName = "stale_ds",
            documents = listOf(mapOf("title" to "Doc", "text" to "Some test text for construction.")),
        )

        root.resolve("output/graphs").createDirectories()
        root.resolve("output/chunks").createDirectories()
        root.resolve("output/logs").createDirectories()
        root.resolve("retriever/faiss_cache_new/stale_ds").createDirectories()

        Files.writeString(root.resolve("output/graphs/stale_ds_old.json"), "[]")
        Files.writeString(root.resolve("output/chunks/stale_ds_old.txt"), "old")
        Files.writeString(root.resolve("output/logs/stale_ds_old.log"), "old")
        Files.writeString(root.resolve("retriever/faiss_cache_new/stale_ds/cache.bin"), "old")

        val otherDataset = root.resolve("output/graphs/stale_ds_other_new.json")
        val otherChunks = root.resolve("output/chunks/stale_ds_other.txt")
        val qaReport = root.resolve("output/logs/stale_ds_qa_results.json")
        Files.writeString(otherDataset, "[]")
        Files.writeString(otherChunks, "unrelated dataset evidence")
        Files.writeString(qaReport, "[]")

        val service = GraphConstructionService(config = config, rootDir = root, llmClient = emptyExtractionClient)
        service.constructGraph("stale_ds")

        assertTrue(!root.resolve("output/graphs/stale_ds_old.json").exists())
        assertTrue(!root.resolve("output/chunks/stale_ds_old.txt").exists())
        assertTrue(!root.resolve("output/logs/stale_ds_old.log").exists())
        assertTrue(!root.resolve("retriever/faiss_cache_new/stale_ds").exists())

        assertEquals("[]", otherDataset.readText())
        assertEquals("unrelated dataset evidence", otherChunks.readText())
        assertEquals("[]", qaReport.readText())
        assertTrue(root.resolve("output/graphs/stale_ds_new.json").exists())
        assertTrue(root.resolve("output/chunks/stale_ds.txt").exists())
    }

    @Test
    fun `construct graph throws when no dataset corpus and no demo corpus`() {
        val root = createRootDir()
        val config = createTestConfig(root)
        val service = GraphConstructionService(config = config, rootDir = root, llmClient = emptyExtractionClient)

        assertFailsWith<DatasetNotFoundException> {
            service.constructGraph("no_data")
        }
    }

    @Test
    fun `reconstruct graph requires existing non-demo dataset`() {
        val root = createRootDir()
        val config = createTestConfig(root)
        val service = GraphConstructionService(config = config, rootDir = root, llmClient = emptyExtractionClient)

        root.resolve("data/demo").createDirectories()
        mapper.writerWithDefaultPrettyPrinter().writeValue(
            root.resolve("data/demo/demo_corpus.json").toFile(),
            listOf(mapOf("title" to "Demo", "text" to "Demo content")),
        )

        assertFailsWith<DatasetNotFoundException> {
            service.reconstructGraph("missing_dataset")
        }
    }

    @Test
    fun `reconstruct graph succeeds for existing dataset`() {
        val root = createRootDir()
        val config = createTestConfig(root)
        writeCorpus(
            root = root,
            datasetName = "existing_ds",
            documents = listOf(mapOf("title" to "Doc", "text" to "Existing dataset corpus text.")),
        )

        val service = GraphConstructionService(config = config, rootDir = root, llmClient = emptyExtractionClient)
        val result = service.reconstructGraph("existing_ds")

        assertTrue(result.success)
        assertEquals("Dataset reconstructed successfully", result.message)
        assertTrue(root.resolve("output/graphs/existing_ds_new.json").exists())
        assertTrue(root.resolve("output/chunks/existing_ds.txt").exists())
    }

    @Test
    fun `visualization reads both Python graph formats`() {
        val root = createRootDir()
        val service = GraphConstructionService(config = createTestConfig(root), rootDir = root, llmClient = emptyExtractionClient)
        val directory = root.resolve("output/graphs").also { it.createDirectories() }
        Files.writeString(
            directory.resolve("relations_new.json"),
            """
            [
              {
                "start_node": {"label":"entity","properties":{"name":"Alice","schema_type":"person","chunk id":"1"}},
                "end_node": {"label":"entity","properties":{"name":"Tokyo"}},
                "relation":"located_in"
              },
              {"start_node":{"properties":{"name":"Alice"}}}
            ]
            """.trimIndent(),
        )
        Files.writeString(
            directory.resolve("standard_new.json"),
            """
            {
              "nodes":[{"id":"a","type":"person","attributes":["leader"]},{"id":"b"}],
              "edges":[{"source":"a","target":"b","weight":2.5}]
            }
            """.trimIndent(),
        )

        val relationships = mapper.readTree(assertNotNull(service.loadGraphVisualization("relations")).toString())
        assertEquals("person", relationships["nodes"][0]["category"].asText())
        assertEquals("1", relationships["nodes"][0]["properties"]["chunk id"].asText())
        assertEquals(25, relationships["nodes"][0]["symbolSize"].asInt())
        assertEquals(1, relationships["links"].size())
        assertTrue(relationships["categories"][0]["itemStyle"].has("color"))

        val standard = mapper.readTree(assertNotNull(service.loadGraphVisualization("standard")).toString())
        assertEquals("a", standard["nodes"][0]["name"].asText())
        assertEquals(18, standard["nodes"][0]["symbolSize"].asInt())
        assertEquals("leader", standard["nodes"][0]["attributes"][0].asText())
        assertEquals("related_to", standard["links"][0]["name"].asText())
        assertEquals(2.5, standard["links"][0]["value"].asDouble())
    }

    @Test
    fun `failed reconstruction leaves the previous graph and chunks readable`() {
        val root = createRootDir()
        val graph = root.resolve("output/graphs/preserved_new.json")
        val chunks = root.resolve("output/chunks/preserved.txt")
        listOf(graph, chunks).forEach { it.parent.createDirectories() }
        Files.writeString(graph, "[]")
        Files.writeString(chunks, "id: old\tChunk: last good document\n")
        val corpus = root.resolve("data/uploaded/preserved/corpus.json")
        corpus.parent.createDirectories()
        Files.writeString(corpus, "invalid corpus")
        val service = GraphConstructionService(createTestConfig(root), rootDir = root, llmClient = emptyExtractionClient)

        assertFailsWith<Exception> { service.reconstructGraph("preserved") }

        assertEquals("[]", graph.readText())
        assertEquals("id: old\tChunk: last good document\n", chunks.readText())
        assertNotNull(service.loadGraphVisualization("preserved"))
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

    private fun createRootDir(): Path = Files.createTempDirectory("youtu-graphrag-graph-construction-test")
}
