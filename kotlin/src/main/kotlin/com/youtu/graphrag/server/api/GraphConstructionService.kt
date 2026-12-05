package com.youtu.graphrag.server.api

import com.fasterxml.jackson.databind.JsonNode
import com.fasterxml.jackson.databind.ObjectMapper
import com.fasterxml.jackson.module.kotlin.registerKotlinModule
import com.youtu.graphrag.shared.config.ConfigManager
import com.youtu.graphrag.shared.constructor.KTBuilder
import com.youtu.graphrag.shared.io.pruneConstructionArtifacts
import com.youtu.graphrag.shared.io.writeAtomically
import com.youtu.graphrag.shared.llm.LlmClient
import com.youtu.graphrag.shared.llm.LlmClientFactory
import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonObject
import java.nio.file.Path
import kotlin.io.path.createDirectories
import kotlin.io.path.exists

class DatasetNotFoundException(
    message: String,
) : RuntimeException(message)

data class GraphConstructionResult(
    val success: Boolean,
    val message: String,
    val graphData: JsonObject,
)

class GraphConstructionService(
    private val config: ConfigManager,
    private val rootDir: Path = Path.of("."),
    private val llmClient: LlmClient = LlmClientFactory.fromEnvironment(),
) {
    private val logger = KotlinLogging.logger {}
    private val mapper = ObjectMapper().registerKotlinModule()
    private val json = Json { ignoreUnknownKeys = true }

    private val graphsDir = resolveConfiguredPath(config.output.graphsDir)
    private val chunksDir = resolveConfiguredPath(config.output.chunksDir)
    private val logsDir = resolveConfiguredPath(config.output.logsDir)
    private val cacheDir = resolveConfiguredPath(config.retrieval.cacheDir)
    private val schemasDir = rootDir.resolve("schemas")
    private val buildLocks =
        Array(32) {
            java.util.concurrent.locks
                .ReentrantLock()
        }

    private fun requireSafeDatasetName(datasetName: String): String {
        require(Regex("""^[\p{L}\p{N}_-]+$""").matches(datasetName)) {
            "Invalid dataset name"
        }
        return datasetName
    }

    fun constructGraph(datasetName: String): GraphConstructionResult = buildGraph(datasetName, reconstruct = false)

    fun reconstructGraph(datasetName: String): GraphConstructionResult = buildGraph(datasetName, reconstruct = true)

    private fun buildGraph(
        datasetName: String,
        reconstruct: Boolean,
    ): GraphConstructionResult {
        val safeDatasetName = requireSafeDatasetName(datasetName)
        val lock = buildLocks[Math.floorMod(safeDatasetName.hashCode(), buildLocks.size)]
        lock.lockInterruptibly()
        try {
            val corpusPath =
                (if (reconstruct) resolveCorpusPathForReconstruct(safeDatasetName) else resolveCorpusPathWithDemoFallback(safeDatasetName))
                    ?: throw DatasetNotFoundException("Dataset not found")
            val schemaPath = resolveSchemaPath(safeDatasetName)
            val builder =
                KTBuilder(
                    datasetName = safeDatasetName,
                    schemaPath = schemaPath.toAbsolutePath().toString(),
                    mode = config.construction.mode,
                    config = config,
                    rootDir = rootDir,
                    llmClient = llmClient,
                    evolveSchema = schemaPath.fileName.toString() == "$safeDatasetName.json",
                )

            builder.buildKnowledgeGraph(corpusPath.toAbsolutePath().toString())
            runCatching {
                pruneConstructionArtifacts(
                    dataset = safeDatasetName,
                    graphFile = graphsDir.resolve("${safeDatasetName}_new.json"),
                    chunkFile = chunksDir.resolve("$safeDatasetName.txt"),
                    graphsDir = graphsDir,
                    chunksDir = chunksDir,
                    logsDir = logsDir,
                    cache = cacheDir.resolve(safeDatasetName),
                    uploadedDir = rootDir.resolve("data/uploaded"),
                    configuredDatasets = config.datasets.keys,
                    configuredGraphs =
                        config.datasets.values
                            .mapNotNull { dataset ->
                                dataset.graphOutput.takeIf { it.isNotBlank() }?.let(::resolveConfiguredPath)
                            }.toSet(),
                )
            }.onFailure { logger.warn(it) { "Failed to remove stale artifacts for '$safeDatasetName'" } }
            return GraphConstructionResult(
                success = true,
                message = if (reconstruct) "Dataset reconstructed successfully" else "Graph construction completed!",
                graphData = loadGraphVisualization(safeDatasetName) ?: defaultGraphVisualization(),
            )
        } finally {
            lock.unlock()
        }
    }

    fun loadGraphVisualization(datasetName: String): JsonObject? {
        val safeDatasetName = requireSafeDatasetName(datasetName)
        val graphFile = graphsDir.resolve("${safeDatasetName}_new.json")
        if (!graphFile.exists()) {
            return null
        }

        val payload =
            runCatching {
                val graph = mapper.readTree(graphFile.toFile())
                when {
                    graph.isArray -> buildRelationshipVisualization(graph)
                    graph.isObject && graph.has("nodes") -> buildStandardVisualization(graph)
                    else -> return EMPTY_GRAPH_VISUALIZATION
                }
            }.getOrElse { error ->
                logger.warn(error) { "Failed to parse graph file: $graphFile" }
                return EMPTY_GRAPH_VISUALIZATION
            }
        return json.parseToJsonElement(mapper.writeValueAsString(payload)).jsonObject
    }

    private fun resolveCorpusPathWithDemoFallback(datasetName: String): Path? {
        val uploadedCorpus = rootDir.resolve("data/uploaded/$datasetName/corpus.json")
        if (uploadedCorpus.exists()) {
            return uploadedCorpus
        }

        val demoCorpus = rootDir.resolve("data/demo/demo_corpus.json")
        if (demoCorpus.exists()) {
            return demoCorpus
        }

        return null
    }

    private fun resolveCorpusPathForReconstruct(datasetName: String): Path? {
        if (datasetName == "demo") {
            val demoCorpus = rootDir.resolve("data/demo/demo_corpus.json")
            return if (demoCorpus.exists()) demoCorpus else null
        }

        val uploadedCorpus = rootDir.resolve("data/uploaded/$datasetName/corpus.json")
        return if (uploadedCorpus.exists()) uploadedCorpus else null
    }

    private fun resolveSchemaPath(datasetName: String): Path {
        val datasetSchema = schemasDir.resolve("$datasetName.json")
        if (datasetName != "demo" && datasetSchema.exists()) {
            return datasetSchema
        }

        return ensureDemoSchemaExists()
    }

    private fun ensureDemoSchemaExists(): Path {
        val demoSchemaPath = schemasDir.resolve("demo.json")
        if (demoSchemaPath.exists()) {
            return demoSchemaPath
        }

        schemasDir.createDirectories()
        writeAtomically(demoSchemaPath) { staged ->
            mapper.writerWithDefaultPrettyPrinter().writeValue(staged.toFile(), DEMO_SCHEMA)
        }
        return demoSchemaPath
    }

    private fun buildRelationshipVisualization(graph: JsonNode): Map<String, Any> {
        val nodes = linkedMapOf<String, Map<String, Any>>()
        val links = mutableListOf<Map<String, Any>>()

        fun addNode(node: JsonNode): String {
            val properties = node.path("properties")
            val id = properties.path("name").asText("")
            if (id.isNotEmpty()) {
                nodes.getOrPut(id) {
                    mapOf(
                        "id" to id,
                        "name" to displayName(id),
                        "category" to properties.path("schema_type").asText(node.path("label").asText("entity")),
                        "symbolSize" to 25,
                        "properties" to properties,
                    )
                }
            }
            return id
        }

        graph.filter { it.isObject }.forEach { relationship ->
            val source = addNode(relationship.path("start_node"))
            val target = addNode(relationship.path("end_node"))
            if (source.isNotEmpty() && target.isNotEmpty()) {
                links.add(
                    mapOf(
                        "source" to source,
                        "target" to target,
                        "name" to relationship.path("relation").asText("related_to"),
                        "value" to 1,
                    ),
                )
            }
        }

        return visualizationPayload(nodes.values.toList(), links)
    }

    private fun buildStandardVisualization(graph: JsonNode): Map<String, Any> {
        val nodes =
            graph.path("nodes").map { node ->
                val id = node.path("id").asText("")
                val attributes = node.get("attributes") ?: mapper.createArrayNode()
                mapOf(
                    "id" to id,
                    "name" to displayName(node.path("name").asText(id)),
                    "category" to node.path("type").asText("entity"),
                    "value" to attributes.size(),
                    "symbolSize" to (attributes.size() * 3 + 15).coerceIn(15, 40),
                    "attributes" to attributes,
                )
            }
        val links =
            graph.path("edges").map { edge ->
                mapOf(
                    "source" to (edge.get("source") ?: ""),
                    "target" to (edge.get("target") ?: ""),
                    "name" to edge.path("relation").asText("related_to"),
                    "value" to (edge.get("weight") ?: 1),
                )
            }
        return visualizationPayload(nodes, links)
    }

    private fun displayName(name: String): String =
        name.substring(0, name.offsetByCodePoints(0, minOf(30, name.codePointCount(0, name.length))))

    private fun visualizationPayload(
        nodes: List<Map<String, Any>>,
        links: List<Map<String, Any>>,
    ): Map<String, Any> {
        val categories = nodes.map { it.getValue("category") }.distinct()
        return mapOf(
            "nodes" to nodes.take(500),
            "links" to links.take(1000),
            "categories" to
                categories.mapIndexed { index, category ->
                    mapOf(
                        "name" to category,
                        "itemStyle" to mapOf("color" to "hsl(${index * 360.0 / categories.size}, 70%, 60%)"),
                    )
                },
            "stats" to
                mapOf(
                    "total_nodes" to nodes.size,
                    "total_edges" to links.size,
                    "displayed_nodes" to minOf(nodes.size, 500),
                    "displayed_edges" to minOf(links.size, 1000),
                ),
        )
    }

    private fun resolveConfiguredPath(configuredPath: String): Path {
        val raw = Path.of(configuredPath)
        return if (raw.isAbsolute) raw else rootDir.resolve(raw)
    }

    internal fun defaultGraphVisualization(): JsonObject =
        json.parseToJsonElement(mapper.writeValueAsString(DEFAULT_GRAPH_VISUALIZATION)).jsonObject

    companion object {
        private val DEMO_SCHEMA: Map<String, Any> =
            mapOf(
                "Nodes" to
                    listOf(
                        "person",
                        "location",
                        "organization",
                        "event",
                        "object",
                        "concept",
                        "time_period",
                        "creative_work",
                        "biological_entity",
                        "natural_phenomenon",
                    ),
                "Relations" to
                    listOf(
                        "is_a",
                        "part_of",
                        "located_in",
                        "created_by",
                        "used_by",
                        "participates_in",
                        "related_to",
                        "belongs_to",
                        "influences",
                        "precedes",
                        "arrives_in",
                        "comparable_to",
                    ),
                "Attributes" to
                    listOf(
                        "name",
                        "date",
                        "size",
                        "type",
                        "description",
                        "status",
                        "quantity",
                        "value",
                        "position",
                        "duration",
                        "time",
                    ),
            )

        private val EMPTY_GRAPH_VISUALIZATION =
            Json.parseToJsonElement("""{"nodes":[],"links":[],"categories":[],"stats":{}}""").jsonObject

        private val DEFAULT_GRAPH_VISUALIZATION: Map<String, Any> =
            mapOf(
                "nodes" to
                    listOf(
                        mapOf(
                            "id" to "node1",
                            "name" to "Example Entity 1",
                            "category" to "person",
                            "value" to 5,
                            "symbolSize" to 25,
                        ),
                        mapOf(
                            "id" to "node2",
                            "name" to "Example Entity 2",
                            "category" to "location",
                            "value" to 3,
                            "symbolSize" to 20,
                        ),
                    ),
                "links" to
                    listOf(
                        mapOf(
                            "source" to "node1",
                            "target" to "node2",
                            "name" to "located_in",
                            "value" to 1,
                        ),
                    ),
                "categories" to
                    listOf(
                        mapOf("name" to "person", "itemStyle" to mapOf("color" to "#ff6b6b")),
                        mapOf("name" to "location", "itemStyle" to mapOf("color" to "#4ecdc4")),
                    ),
                "stats" to
                    mapOf(
                        "total_nodes" to 2,
                        "total_edges" to 1,
                        "displayed_nodes" to 2,
                        "displayed_edges" to 1,
                    ),
            )
    }
}
