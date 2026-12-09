package com.youtu.graphrag.shared.constructor

import com.fasterxml.jackson.core.JsonProcessingException
import com.fasterxml.jackson.core.type.TypeReference
import com.fasterxml.jackson.core.util.DefaultPrettyPrinter
import com.fasterxml.jackson.core.util.Separators
import com.fasterxml.jackson.databind.JsonNode
import com.fasterxml.jackson.databind.ObjectMapper
import com.fasterxml.jackson.module.kotlin.registerKotlinModule
import com.knuddels.jtokkit.Encodings
import com.knuddels.jtokkit.api.Encoding
import com.knuddels.jtokkit.api.EncodingType
import com.knuddels.jtokkit.api.IntArrayList
import com.youtu.graphrag.shared.config.ConfigManager
import com.youtu.graphrag.shared.graph.GraphArtifactCodec
import com.youtu.graphrag.shared.graph.GraphNode
import com.youtu.graphrag.shared.graph.GraphRelationship
import com.youtu.graphrag.shared.io.constructionChunkPath
import com.youtu.graphrag.shared.io.publishFilePair
import com.youtu.graphrag.shared.io.withArtifactLock
import com.youtu.graphrag.shared.io.withConstructionLock
import com.youtu.graphrag.shared.io.withStagedFile
import com.youtu.graphrag.shared.io.writeAtomically
import com.youtu.graphrag.shared.llm.LlmClient
import com.youtu.graphrag.shared.llm.LlmClientFactory
import com.youtu.graphrag.shared.llm.LlmOutputParser
import com.youtu.graphrag.shared.retriever.RetrieverEmbedderFactory
import com.youtu.graphrag.shared.treecomm.FastTreeComm
import com.youtu.graphrag.shared.treecomm.TreeCommOptions
import io.github.oshai.kotlinlogging.KotlinLogging
import java.nio.file.Files
import java.nio.file.Path
import java.security.MessageDigest
import java.util.Base64
import java.util.IdentityHashMap
import java.util.concurrent.Callable
import java.util.concurrent.CancellationException
import java.util.concurrent.Executors
import kotlin.io.path.exists
import kotlin.math.max
import kotlin.math.min

private data class ChunkRecord(
    val id: String,
    val documentIndex: Int,
    val text: String,
)

private data class ParsedTriple(
    val subject: String,
    val relation: String,
    val target: String,
)

private data class ExtractionPayload(
    val attributes: Map<String, List<String>>,
    val triples: List<ParsedTriple>,
    val entityTypes: Map<String, String>,
    val newSchemaTypes: Map<String, List<String>>,
)

private typealias EntityEdges = IdentityHashMap<GraphNode, IdentityHashMap<GraphNode, MutableSet<String>>>

class KTBuilder(
    private val datasetName: String,
    private val schemaPath: String,
    private val mode: String,
    private val config: ConfigManager,
    private val rootDir: Path = Path.of("."),
    private val llmClient: LlmClient = LlmClientFactory.fromEnvironment(),
    private val evolveSchema: Boolean = true,
) {
    internal var extractionExecutorFactory: (Int) -> java.util.concurrent.ExecutorService = Executors::newFixedThreadPool

    private val logger = KotlinLogging.logger {}
    private val mapper = ObjectMapper().registerKotlinModule()
    private val schemaFile: Path = resolvePath(schemaPath)
    private val schemaLock = SCHEMA_LOCKS[Math.floorMod(schemaFile.toAbsolutePath().normalize().hashCode(), SCHEMA_LOCKS.size)]
    private val promptJsonWriter =
        mapper.writer(
            DefaultPrettyPrinter(
                Separators
                    .createDefaultInstance()
                    .withObjectFieldValueSpacing(Separators.Spacing.AFTER)
                    .withObjectEntrySpacing(Separators.Spacing.AFTER)
                    .withArrayValueSpacing(Separators.Spacing.AFTER)
                    .withObjectEmptySeparator("")
                    .withArrayEmptySeparator(""),
            ).withObjectIndenter(DefaultPrettyPrinter.NopIndenter.instance)
                .withArrayIndenter(DefaultPrettyPrinter.NopIndenter.instance),
        )

    @Volatile
    private var schema: Map<String, Any?> = loadSchema(schemaFile).orEmpty()
    private val tokenizer: Encoding = TOKENIZER_REGISTRY.getEncoding(EncodingType.CL100K_BASE)

    fun buildKnowledgeGraph(
        corpusPath: String,
        graphOutputPath: String? = null,
    ): List<GraphRelationship> {
        require(datasetName.isNotBlank()) { "datasetName must not be blank" }
        require(schemaPath.isNotBlank()) { "schemaPath must not be blank" }
        require(corpusPath.isNotBlank()) { "corpusPath must not be blank" }
        require(mode.isNotBlank()) { "mode must not be blank" }

        val corpusFile = resolvePath(corpusPath)
        require(corpusFile.exists()) { "Corpus file not found: $corpusFile" }

        val graphFile =
            graphOutputPath?.takeIf { it.isNotBlank() }?.let(::resolveOutputPath)
                ?: resolveOutputPath(config.output.graphsDir).resolve("${datasetName}_new.json")
        val chunkFile =
            constructionChunkPath(
                resolveOutputPath(config.output.graphsDir).resolve("${datasetName}_new.json"),
                resolveOutputPath(config.output.chunksDir).resolve("$datasetName.txt"),
                graphFile,
            )
        val inputs = listOf(schemaFile, corpusFile)

        fun samePath(
            left: Path,
            right: Path,
        ): Boolean =
            left.toFile().canonicalFile == right.toFile().canonicalFile ||
                (Files.exists(left) && Files.exists(right) && Files.isSameFile(left, right))
        require(!samePath(graphFile, chunkFile)) { "Graph and chunk outputs must use different paths" }
        require(listOf(graphFile, chunkFile).none { output -> inputs.any { samePath(output, it) } }) {
            "Graph and chunk outputs must not overwrite the schema or corpus"
        }
        schema = loadSchema(schemaFile).orEmpty()
        val chunks = createChunks(loadDocuments(corpusFile))
        val relationships = buildRelationships(chunks)
        withStagedFile(chunkFile) { stagedChunks ->
            withStagedFile(graphFile) { stagedGraph ->
                writeChunksFile(chunks, stagedChunks)
                GraphArtifactCodec.write(stagedGraph, graphFile, relationships, mapper)
                withConstructionLock(resolveOutputPath(config.output.graphsDir)) {
                    withArtifactLock(chunkFile) {
                        publishFilePair(stagedChunks, chunkFile, stagedGraph, graphFile)
                    }
                }
            }
        }

        logger.info {
            "Knowledge graph built for '$datasetName' with ${relationships.size} relation(s) and ${chunks.size} chunk(s)"
        }

        return relationships
    }

    private fun loadSchema(schemaFile: Path): MutableMap<String, Any?>? {
        if (!schemaFile.exists()) {
            return mutableMapOf()
        }

        return runCatching {
            mapper.readValue(schemaFile.toFile(), object : TypeReference<MutableMap<String, Any?>>() {})
        }.getOrElse { error ->
            logger.warn(error) { "Failed to read schema file '$schemaFile'." }
            null
        }
    }

    private fun loadDocuments(corpusFile: Path): List<String> {
        val contents = Files.readString(corpusFile)
        val root =
            try {
                mapper.readTree(contents)
            } catch (error: JsonProcessingException) {
                val repaired = LlmOutputParser.parseJsonValue(contents) ?: throw error
                mapper.valueToTree<JsonNode>(repaired)
            }

        return if (root.isArray) root.map { documentText(it).orEmpty() } else listOfNotNull(documentText(root))
    }

    private fun documentText(node: JsonNode): String? =
        when {
            node.isObject -> {
                val title =
                    node
                        .path("title")
                        .takeIf { it.isTextual }
                        ?.asText()
                        .orEmpty()
                val text =
                    node
                        .path("text")
                        .takeIf { it.isTextual }
                        ?.asText()
                        .orEmpty()
                "$title $text".trim()
            }

            node.isTextual -> {
                node.asText()
            }

            else -> {
                null
            }
        }

    private fun createChunks(documents: List<String>): List<ChunkRecord> {
        val skipChunking = datasetName in config.construction.datasetsNoChunk

        return documents.flatMapIndexed { documentIndex, document ->
            if (document.isBlank()) return@flatMapIndexed emptyList()
            val chunkTexts =
                if (skipChunking) {
                    listOf(document)
                } else {
                    splitTextWithOverlap(
                        text = document,
                        chunkSize = config.construction.chunkSize,
                        overlap = config.construction.overlap,
                        minTailTokens = config.construction.minTailTokens,
                    )
                }

            chunkTexts.mapIndexed { chunkIndex, chunkText ->
                ChunkRecord(buildChunkId(documentIndex, chunkIndex, chunkText), documentIndex, chunkText)
            }
        }
    }

    private fun splitTextWithOverlap(
        text: String,
        chunkSize: Int,
        overlap: Int,
        minTailTokens: Int,
    ): List<String> {
        if (text.isBlank()) {
            return emptyList()
        }

        val normalizedChunkSize = max(1, chunkSize)
        return runCatching {
            val encodedTokens = tokenizer.encode(text)
            if (encodedTokens.size() <= normalizedChunkSize) {
                return@runCatching listOf(text)
            }

            val step = (normalizedChunkSize - overlap.coerceAtLeast(0)).takeIf { it > 0 } ?: normalizedChunkSize
            val windows = mutableListOf<Pair<Int, Int>>()

            var start = 0
            val totalTokens = encodedTokens.size()
            while (start < totalTokens) {
                val end = min(start + normalizedChunkSize, totalTokens)
                windows.add(start to end)
                start += step
            }

            if (windows.size >= 2) {
                var index = 0
                while (index < windows.size) {
                    val current = windows[index]
                    val currentLength = current.second - current.first
                    if (currentLength < minTailTokens) {
                        when {
                            index > 0 -> {
                                val previous = windows[index - 1]
                                windows[index - 1] = previous.first to current.second
                                windows.removeAt(index)
                                continue
                            }

                            index + 1 < windows.size -> {
                                val next = windows[index + 1]
                                windows[index + 1] = current.first to next.second
                                windows.removeAt(index)
                                continue
                            }
                        }
                    }
                    index += 1
                }
            }

            val tokenArray = encodedTokens.toArray()
            windows.mapNotNull { (windowStart, windowEnd) ->
                val tokenSpanLength = windowEnd - windowStart
                val tokenSpan = IntArrayList(tokenSpanLength)
                for (tokenIndex in windowStart until windowEnd) {
                    tokenSpan.add(tokenArray[tokenIndex])
                }

                val chunk = tokenizer.decode(tokenSpan)
                val visibleChunk = chunk.trim()
                if (tokenSpanLength < 5 || visibleChunk.codePointCount(0, visibleChunk.length) < 5) {
                    null
                } else {
                    chunk
                }
            }
        }.getOrElse { error ->
            logger.warn(error) { "jtokkit token chunking failed for '$datasetName'; falling back to character chunking." }
            splitTextWithCharOverlap(
                text = text,
                chunkSize = normalizedChunkSize,
                overlap = overlap,
                minTailTokens = minTailTokens,
            )
        }
    }

    private fun splitTextWithCharOverlap(
        text: String,
        chunkSize: Int,
        overlap: Int,
        minTailTokens: Int,
    ): List<String> {
        if (text.length <= chunkSize) {
            return listOf(text)
        }

        val step = (chunkSize - overlap.coerceAtLeast(0)).takeIf { it > 0 } ?: chunkSize
        val windows = mutableListOf<Pair<Int, Int>>()

        var start = 0
        while (start < text.length) {
            val end = min(start + chunkSize, text.length)
            windows.add(start to end)
            start += step
        }

        if (windows.size >= 2) {
            var index = 0
            while (index < windows.size) {
                val current = windows[index]
                val currentLength = current.second - current.first
                if (currentLength < minTailTokens) {
                    when {
                        index > 0 -> {
                            val previous = windows[index - 1]
                            windows[index - 1] = previous.first to current.second
                            windows.removeAt(index)
                            continue
                        }

                        index + 1 < windows.size -> {
                            val next = windows[index + 1]
                            windows[index + 1] = current.first to next.second
                            windows.removeAt(index)
                            continue
                        }
                    }
                }
                index += 1
            }
        }

        return windows.mapNotNull { (windowStart, windowEnd) ->
            val chunk = text.substring(windowStart, windowEnd).trim()
            if (chunk.length < 5) {
                null
            } else {
                chunk
            }
        }
    }

    private fun buildChunkId(
        documentIndex: Int,
        chunkIndex: Int,
        text: String,
    ): String {
        val digest = MessageDigest.getInstance("SHA-256")
        val input = "$datasetName|$documentIndex|$chunkIndex|$text"
        val encoded = Base64.getUrlEncoder().withoutPadding().encodeToString(digest.digest(input.toByteArray(Charsets.UTF_8)))
        return encoded.take(8).padEnd(8, '0')
    }

    private fun buildRelationships(chunks: List<ChunkRecord>): List<GraphRelationship> {
        val relationships = mutableListOf<GraphRelationship>()
        val entityByName = linkedMapOf<String, GraphNode>()
        val seenEntityTriples = EntityEdges()

        var successful = 0
        extractDocuments(chunks) { chunk, extraction ->
            successful++
            if (mode == "agent" && evolveSchema) updateSchemaWithNewTypes(extraction.newSchemaTypes)
            val extractedCount =
                addExtractionRelationships(
                    chunk = chunk,
                    extraction = extraction,
                    relationships = relationships,
                    entityByName = entityByName,
                    seenEntityTriples = seenEntityTriples,
                )
            if (extractedCount == 0) {
                logger.debug { "No extraction relationships generated for chunk ${chunk.id}" }
            }
        }

        check(chunks.isEmpty() || successful > 0) { "Extraction failed for all chunks in '$datasetName'" }
        if (successful < chunks.size) {
            logger.warn { "Publishing successful extractions for $successful of ${chunks.size} chunks in '$datasetName'." }
        }
        addCommunityRelationships(relationships)
        return groupRelationshipsByEndpoints(relationships)
    }

    private fun groupRelationshipsByEndpoints(relationships: List<GraphRelationship>): List<GraphRelationship> {
        val nodeOrder = mutableListOf<GraphNode>()
        val outgoing = IdentityHashMap<GraphNode, MutableList<GraphRelationship>>()

        fun outgoingEdges(node: GraphNode): MutableList<GraphRelationship> =
            outgoing.getOrPut(node) {
                nodeOrder.add(node)
                mutableListOf()
            }

        relationships.forEach { relationship ->
            outgoingEdges(relationship.startNode).add(relationship)
            outgoingEdges(relationship.endNode)
        }
        return nodeOrder.flatMap { source ->
            val targetOrder = mutableListOf<GraphNode>()
            val byTarget = IdentityHashMap<GraphNode, MutableList<GraphRelationship>>()
            outgoing.getValue(source).forEach { relationship ->
                val target = relationship.endNode
                byTarget
                    .getOrPut(target) {
                        targetOrder.add(target)
                        mutableListOf()
                    }.add(relationship)
            }
            targetOrder.flatMap(byTarget::getValue)
        }
    }

    private fun extractDocuments(
        chunks: List<ChunkRecord>,
        apply: (ChunkRecord, ExtractionPayload) -> Unit,
    ) {
        val workers = minOf(chunks.size, config.construction.maxWorkers, Runtime.getRuntime().availableProcessors() + 4)
        if (workers <= 1 || (mode == "agent" && evolveSchema)) {
            chunks.forEach { chunk -> extractChunkKnowledge(chunk.text)?.let { apply(chunk, it) } }
            return
        }

        val executor = extractionExecutorFactory(workers)
        try {
            val remaining = chunks.iterator()
            val pending = ArrayDeque<Pair<ChunkRecord, java.util.concurrent.Future<ExtractionPayload?>>>()

            fun submitNext() {
                if (!remaining.hasNext()) return
                val chunk = remaining.next()
                pending.addLast(chunk to executor.submit(Callable { extractChunkKnowledge(chunk.text) }))
            }
            repeat(workers) { submitNext() }
            while (pending.isNotEmpty()) {
                val (chunk, future) = pending.removeFirst()
                val extraction = future.get()
                submitNext()
                if (extraction != null) apply(chunk, extraction)
            }
        } finally {
            executor.shutdownNow()
        }
    }

    private fun addCommunityRelationships(relationships: MutableList<GraphRelationship>) {
        if (relationships.isEmpty()) return

        val maxCommunities = config.treeComm.maxTotalCommunities.coerceAtLeast(1)
        val treeCommOptions =
            TreeCommOptions(
                embeddingModel = config.treeComm.embeddingModel,
                structWeight = config.treeComm.structWeight,
                enableFastMode = config.treeComm.enableFastMode,
                maxTotalCommunities = maxCommunities,
                enableSummary = config.treeComm.enableSummary,
                mergeThreshold = config.treeComm.mergeThreshold,
                maxIterations = config.treeComm.maxIterations,
                summaryMaxWords = config.treeComm.summaryMaxWords,
            )
        val communities =
            FastTreeComm(
                llmClient = llmClient,
                embedder =
                    config.treeComm.embeddingModel
                        .takeUnless { it in FastTreeComm.MINILM_MODEL_NAMES }
                        ?.let { RetrieverEmbedderFactory.fromConfig(config, explicitModelName = it) },
            ).findCommunities(
                relationships = relationships,
                options = treeCommOptions,
                identifyByInstance = true,
            )

        communities.forEach { community ->
            if (community.members.size < 2) return@forEach

            val communityNode =
                GraphNode(
                    label = "community",
                    properties =
                        mapOf(
                            "name" to community.name,
                            "description" to (community.summary ?: "Community of ${community.members.size} members"),
                            "community_id" to community.id,
                            "node_count" to community.members.size.toString(),
                            "edge_count" to community.edgeCount.toString(),
                            "members" to community.members.map { it.properties.getValue("name") },
                        ),
                )

            community.members.forEach { memberNode ->
                relationships.add(
                    GraphRelationship(
                        startNode = memberNode,
                        relation = "member_of",
                        endNode = communityNode,
                    ),
                )
            }

            community.keywords.forEach { keywordEntity ->
                val keywordName = keywordEntity.properties.getValue("name")
                val keywordNode =
                    GraphNode(
                        label = "keyword",
                        properties = mapOf("name" to keywordName),
                    )
                relationships.add(
                    GraphRelationship(
                        startNode = keywordEntity,
                        relation = "represented_by",
                        endNode = keywordNode,
                    ),
                )
                relationships.add(
                    GraphRelationship(
                        startNode = keywordEntity,
                        relation = "kw_filter_by",
                        endNode = keywordNode,
                    ),
                )
                relationships.add(
                    GraphRelationship(
                        startNode = keywordNode,
                        relation = "keyword_of",
                        endNode = communityNode,
                    ),
                )
            }
        }
    }

    private fun extractChunkKnowledge(chunkText: String): ExtractionPayload? {
        val prompt = renderConstructionPrompt(chunkText)
        val llmResponse =
            try {
                llmClient.complete(prompt)
            } catch (error: CancellationException) {
                throw error
            } catch (error: InterruptedException) {
                throw error
            } catch (error: Exception) {
                logger.warn(error) { "LLM extraction failed for a chunk in '$datasetName'." }
                return null
            }
        if (llmResponse.isBlank()) {
            return null
        }
        val parsed = LlmOutputParser.parseJsonObject(llmResponse)
        if (parsed == null) {
            return null
        }

        return ExtractionPayload(
            attributes = normalizeAttributes(parsed["attributes"]),
            triples = normalizeTriples(parsed["triples"]),
            entityTypes = normalizeEntityTypes(parsed["entity_types"]),
            newSchemaTypes = normalizeSchemaTypes(parsed["new_schema_types"]),
        )
    }

    private fun renderConstructionPrompt(chunkText: String): String {
        val schemaJson = promptJsonWriter.writeValueAsString(schema)
        val values = mapOf("schema" to schemaJson, "chunk" to chunkText)
        val basePromptType =
            when (datasetName) {
                "novel" -> "novel"
                "novel_eng" -> "novel_eng"
                else -> "general"
            }
        val promptType = if (mode == "agent") "${basePromptType}_agent" else basePromptType
        val configuredPrompts = config.prompts["construction"].orEmpty()
        val candidates =
            if (mode ==
                "agent"
            ) {
                listOf(promptType, basePromptType, "general_agent", "general")
            } else {
                listOf(promptType, "general")
            }
        val template =
            candidates.firstNotNullOfOrNull(configuredPrompts::get)
                ?: return inlineFallbackPrompt(schemaJson = schemaJson, chunkText = chunkText)

        return CONSTRUCTION_PLACEHOLDERS.replace(template) { match ->
            when (match.value) {
                "{{" -> "{"
                "}}" -> "}"
                else -> values[match.groupValues[1]] ?: match.value
            }
        }
    }

    private fun inlineFallbackPrompt(
        schemaJson: String,
        chunkText: String,
    ): String =
        """
        You are an expert information extractor and structured data organizer.
        Extract entities, attributes, relations, and entity types from the chunk.
        Return a JSON object with keys: attributes, triples, entity_types, and optional new_schema_types.
        Schema:
        $schemaJson
        Chunk:
        $chunkText
        """.trimIndent()

    private fun addExtractionRelationships(
        chunk: ChunkRecord,
        extraction: ExtractionPayload,
        relationships: MutableList<GraphRelationship>,
        entityByName: MutableMap<String, GraphNode>,
        seenEntityTriples: EntityEdges,
    ): Int {
        var addedCount = 0
        val stagedEntities = linkedMapOf<String, GraphNode>()

        fun entity(name: String): GraphNode {
            entityByName[name]?.let { return it }
            val properties = linkedMapOf<String, Any?>("name" to name, "chunk id" to chunk.id)
            extraction.entityTypes[name]?.let { properties["schema_type"] = it }
            val node = GraphNode(label = "entity", properties = properties)
            if (mode == "agent") {
                entityByName[name] = node
            } else {
                // Python's noagent extraction makes new nodes visible after the chunk is attached.
                stagedEntities.putIfAbsent(name, node)
            }
            return node
        }

        extraction.attributes.forEach { (entityName, attributes) ->
            attributes.forEach { attribute ->
                val entityNode = entity(entityName)
                val attributeNode =
                    GraphNode(
                        label = "attribute",
                        properties =
                            mapOf(
                                "name" to attribute,
                                "chunk id" to chunk.id,
                            ),
                    )
                relationships.add(
                    GraphRelationship(
                        startNode = entityNode,
                        relation = "has_attribute",
                        endNode = attributeNode,
                    ),
                )
                addedCount += 1
            }
        }

        extraction.triples.forEach { triple ->
            val sourceNode = entity(triple.subject)
            val targetNode = entity(triple.target)
            val relations =
                seenEntityTriples
                    .getOrPut(sourceNode) { IdentityHashMap() }
                    .getOrPut(targetNode) { mutableSetOf() }
            if (!relations.add(triple.relation)) return@forEach

            relationships.add(
                GraphRelationship(
                    startNode = sourceNode,
                    relation = triple.relation,
                    endNode = targetNode,
                ),
            )
            addedCount += 1
        }

        entityByName.putAll(stagedEntities)
        return addedCount
    }

    private fun normalizeAttributes(value: Any?): Map<String, List<String>> {
        if (value !is Map<*, *>) {
            return emptyMap()
        }

        return value.entries
            .mapNotNull { (key, rawAttributes) ->
                val entity = key?.toString()?.trim().orEmpty()
                if (entity.isBlank()) {
                    null
                } else {
                    entity to toStringList(rawAttributes)
                }
            }.toMap()
    }

    private fun normalizeTriples(value: Any?): List<ParsedTriple> {
        if (value !is List<*>) {
            return emptyList()
        }

        return value.mapNotNull { entry -> parseTriple(entry) }
    }

    private fun parseTriple(value: Any?): ParsedTriple? {
        val parsed =
            when (value) {
                is List<*> -> {
                    if (value.size < 3) {
                        return null
                    }
                    ParsedTriple(
                        subject = value[0]?.toString()?.trim().orEmpty(),
                        relation = value[1]?.toString()?.trim().orEmpty(),
                        target = value[2]?.toString()?.trim().orEmpty(),
                    )
                }

                is Map<*, *> -> {
                    val subject =
                        value["subject"]
                            ?: value["source"]
                            ?: value["head"]
                            ?: value["entity_mention1"]
                    val relation =
                        value["relation"]
                            ?: value["predicate"]
                    val target =
                        value["object"]
                            ?: value["target"]
                            ?: value["tail"]
                            ?: value["entity_mention2"]

                    ParsedTriple(
                        subject = subject?.toString()?.trim().orEmpty(),
                        relation = relation?.toString()?.trim().orEmpty(),
                        target = target?.toString()?.trim().orEmpty(),
                    )
                }

                is String -> {
                    parseTriple(LlmOutputParser.parseJsonValue(value))
                }

                else -> {
                    null
                }
            } ?: return null

        return if (parsed.subject.isBlank() || parsed.relation.isBlank() || parsed.target.isBlank()) {
            null
        } else {
            parsed
        }
    }

    private fun normalizeEntityTypes(value: Any?): Map<String, String> {
        if (value !is Map<*, *>) {
            return emptyMap()
        }

        return value.entries
            .mapNotNull { (key, typeValue) ->
                val entity = key?.toString()?.trim().orEmpty()
                val schemaType = typeValue?.toString()?.trim().orEmpty()
                if (entity.isBlank() || schemaType.isBlank()) {
                    null
                } else {
                    entity to schemaType
                }
            }.toMap()
    }

    private fun normalizeSchemaTypes(value: Any?): Map<String, List<String>> {
        if (value !is Map<*, *>) {
            return emptyMap()
        }

        val normalized =
            value.entries.associate { (key, rawValue) ->
                key.toString().lowercase() to toStringList(rawValue)
            }

        return mapOf(
            "nodes" to normalized["nodes"].orEmpty(),
            "relations" to normalized["relations"].orEmpty(),
            "attributes" to normalized["attributes"].orEmpty(),
        ).filterValues { it.isNotEmpty() }
    }

    private fun toStringList(value: Any?): List<String> =
        when (value) {
            is List<*> -> {
                value
                    .mapNotNull { entry -> entry?.toString()?.trim() }
                    .filter { entry -> entry.isNotBlank() }
            }

            is String -> {
                listOf(value)
                    .map { entry -> entry.trim() }
                    .filter { entry -> entry.isNotBlank() }
            }

            else -> {
                emptyList()
            }
        }

    private fun updateSchemaWithNewTypes(newSchemaTypes: Map<String, List<String>>) {
        if (newSchemaTypes.isEmpty()) {
            return
        }

        synchronized(schemaLock) {
            val current = loadSchema(schemaFile) ?: return
            val updates =
                listOf("Nodes", "Relations", "Attributes").map { key ->
                    mergeSchemaField(
                        current = current,
                        canonicalKey = key,
                        aliases = listOf(key, key.lowercase()),
                        additions = newSchemaTypes[key.lowercase()].orEmpty(),
                    )
                }
            if (updates.any { it }) {
                runCatching {
                    writeAtomically(schemaFile) { temporary ->
                        mapper.writerWithDefaultPrettyPrinter().writeValue(temporary.toFile(), current)
                    }
                    schema = current
                }.onFailure { error ->
                    logger.warn(error) { "Failed to persist evolved schema to '$schemaFile'" }
                }
            } else {
                schema = current
            }
        }
    }

    private fun mergeSchemaField(
        current: MutableMap<String, Any?>,
        canonicalKey: String,
        aliases: List<String>,
        additions: List<String>,
    ): Boolean {
        if (additions.isEmpty()) {
            return false
        }

        val targetKey = aliases.firstOrNull { key -> current.containsKey(key) } ?: canonicalKey
        val existingValues =
            (current[targetKey] as? List<*>)
                ?.mapNotNull { value -> value?.toString()?.trim() }
                ?.filter { value -> value.isNotBlank() }
                ?.toMutableList()
                ?: mutableListOf()

        var updated = false
        additions.forEach { candidate ->
            val normalized = candidate.trim()
            if (normalized.isBlank()) {
                return@forEach
            }
            if (normalized !in existingValues) {
                existingValues.add(normalized)
                updated = true
            }
        }

        if (updated) {
            current[targetKey] = existingValues
        }
        return updated
    }

    private fun writeChunksFile(
        chunks: List<ChunkRecord>,
        file: Path,
    ) {
        Files.newBufferedWriter(file).use { writer ->
            chunks.forEach { chunk ->
                val escaped =
                    chunk.text
                        .replace("\r", "\\r")
                        .replace("\n", "\\n")
                        .replace("\t", "\\t")
                writer.write("id: ${chunk.id}\tChunk: $escaped\n")
            }
        }
    }

    private fun resolveOutputPath(configPath: String): Path {
        val configured = Path.of(configPath)
        return if (configured.isAbsolute) configured else rootDir.resolve(configured)
    }

    private fun resolvePath(path: String): Path {
        val candidate = Path.of(path)
        return if (candidate.isAbsolute) candidate else rootDir.resolve(candidate)
    }

    companion object {
        private val SCHEMA_LOCKS = Array(64) { Any() }
        private val CONSTRUCTION_PLACEHOLDERS = Regex("""\{\{|}}|\{([A-Za-z_][A-Za-z0-9_]*)}""")
        private val TOKENIZER_REGISTRY = Encodings.newLazyEncodingRegistry()
    }
}
