package com.youtu.graphrag.shared.retriever

import com.fasterxml.jackson.databind.ObjectMapper
import com.fasterxml.jackson.module.kotlin.registerKotlinModule
import com.youtu.graphrag.shared.config.ConfigManager
import com.youtu.graphrag.shared.graph.GraphArtifactCodec
import com.youtu.graphrag.shared.graph.GraphRelationship
import com.youtu.graphrag.shared.io.publishFilePair
import com.youtu.graphrag.shared.io.withArtifactLock
import com.youtu.graphrag.shared.io.withStagedFile
import com.youtu.graphrag.shared.retriever.nlp.QueryNlp
import com.youtu.graphrag.shared.retriever.nlp.QueryNlpFactory
import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withPermit
import kotlinx.coroutines.withTimeoutOrNull
import java.nio.file.Files
import java.nio.file.Path
import java.security.MessageDigest
import java.util.HexFormat
import java.util.Locale
import kotlin.io.path.createDirectories
import kotlin.io.path.exists
import kotlin.io.path.readLines

private data class TripleRecord(
    val source: String,
    val relation: String,
    val target: String,
    val sourceLabel: String,
    val targetLabel: String,
    val sourceProperties: Map<String, String>,
    val targetProperties: Map<String, String>,
) {
    val serialized: String
        get() = "[\"${escape(source)}\", \"${escape(relation)}\", \"${escape(target)}\"]"

    val contextFormat: String
        get() = "(${source}${formatProps(sourceProperties)}, $relation, ${target}${formatProps(targetProperties)})"

    private fun formatProps(props: Map<String, String>): String {
        val filtered = props.filterKeys { it != "name" && it != "chunk id" }
        if (filtered.isEmpty()) return ""
        return " " + filtered.toString()
    }

    val searchableText: String
        get() =
            buildString {
                append(source)
                append(' ')
                append(relation)
                append(' ')
                append(target)
                append(' ')
                append(sourceLabel)
                append(' ')
                append(targetLabel)
                append(' ')
                append(sourceProperties.values.joinToString(" "))
                append(' ')
                append(targetProperties.values.joinToString(" "))
            }

    val chunkIds: Set<String>
        get() =
            setOfNotNull(
                sourceProperties["chunk id"]?.takeIf { it.isNotBlank() },
                targetProperties["chunk id"]?.takeIf { it.isNotBlank() },
            )

    private fun escape(value: String): String = value.replace("\"", "\\\"")
}

private data class RetrievalChunk(
    val id: String,
    val text: String,
)

enum class IrcotPromptSource {
    BACKEND,
    MAIN,
}

private data class ChunkRanking(
    val chunkId: String,
    val score: Double,
)

private data class ScoredTriple(
    val record: TripleRecord,
    val score: Double,
    val ordinal: Int,
)

private data class StrategyScore<T>(
    val strategy: String,
    val scores: Map<T, Double>,
)

private data class FusedScore(
    val score: Double,
    val strategies: Set<String>,
    val dominantStrategy: String,
)

private data class EmbeddingCacheFile(
    val modelTag: String,
    val dimensions: Int,
    val vectors: Map<String, List<Float>> = emptyMap(),
    val inputFingerprint: String? = null,
    val npzSha256: String? = null,
)

private data class RestoredEmbeddingCache(
    val vectors: Map<String, FloatArray> = emptyMap(),
    val needsRepair: Boolean = false,
)

class KTRetriever private constructor(
    private val datasetName: String,
    private val graphPath: String,
    private val recallPaths: Int,
    private val schemaPath: String,
    private val topK: Int,
    private val mode: String,
    private val config: ConfigManager,
    private val rootDir: Path,
    private val tripleRecords: List<TripleRecord>,
    private val adjacencyByNode: Map<String, List<TripleRecord>>,
    private val tripleVectorIndex: SemanticVectorIndex<TripleRecord>?,
    private val tripleOrdinalByRecord: Map<TripleRecord, Int>,
    private val chunkRecords: List<RetrievalChunk>,
    private val chunkVectorIndex: SemanticVectorIndex<RetrievalChunk>?,
    private val chunkById: Map<String, String>,
    private val vectorStrategyTag: String,
    private val queryNlp: QueryNlp,
    private val pythonSearch: PythonGraphSearch?,
) {
    private val logger = KotlinLogging.logger {}
    private val mapper = ObjectMapper().registerKotlinModule()

    companion object {
        private val logger = KotlinLogging.logger {}
        private val mapper = ObjectMapper().registerKotlinModule()
        private val EXCLUDED_OUTPUT_RELATIONS = setOf("represented_by", "kw_filter_by")
        private val COMMUNITY_RELATIONS = setOf("member_of", "keyword_of", "represented_by", "kw_filter_by")

        private val PROMPT_PLACEHOLDERS = Regex("""\{\{|}}|\{([A-Za-z_][A-Za-z0-9_]*)}""")
        private val DEFAULT_CHINESE_NOVEL_ANSWER =
            pythonIndentedPrompt(
                """
            |你是小说知识助手，你的任务是根据提供的小说知识库回答问题。
            |1. 如果知识库中的信息不足以回答问题，请根据你的推理和知识回答。
            |2. 回答要简洁明了。
            |3. 对于事实性问题，提供具体的事实或人物名称。
            |4. 对于时间性问题，提供具体的时间、年份或时间段。
            |问题：{question}
            |相关知识：{context}
            |答案（简洁明了）：
                """.trimMargin(),
                indent = 16,
            )

        private val DEFAULT_ENGLISH_NOVEL_ANSWER =
            pythonIndentedPrompt(
                """
            |You are a novel knowledge assistant. Your task is to answer the question based on the provided novel knowledge context.
            |1. If the knowledge is insufficient, answer the question based on your own knowledge.
            |2. Be precise and concise in your answer.
            |3. For factual questions, provide the specific fact or entity name
            |4. For temporal questions, provide the specific date, year, or time period
            |
            |Question: {question}
            |
            |Knowledge Context:
            |{context}${" ".repeat(3)}
            |
            |Answer (be specific and direct):
                """.trimMargin(),
                indent = 16,
            )

        private val DEFAULT_ANSWER_PROMPT =
            pythonIndentedPrompt(
                """
            |You are an expert knowledge assistant. Your task is to answer the question based on the provided knowledge context.
            |
            |1. Use ONLY the information from the provided knowledge context and try your best to answer the question.
            |2. If the knowledge is insufficient, reject to answer the question.
            |3. Be precise and concise in your answer
            |4. For factual questions, provide the specific fact or entity name
            |5. For temporal questions, provide the specific date, year, or time period
            |
            |Question: {question}
            |
            |Knowledge Context:
            |{context}
            |
            |Answer (be specific and direct):
                """.trimMargin(),
                indent = 16,
            )

        private val DEFAULT_BACKEND_IRCOT =
            "\n" +
                """
                You are an expert knowledge assistant using iterative retrieval with chain-of-thought reasoning.
                Current Question: {original_question}
                Current Iteration Query: {current_iteration_query}
                Knowledge Context:
                {context}
                Previous Thoughts: {previous_thoughts}
                Instructions:
                1. If enough info answer with: So the answer is: <answer>
                2. Else propose new query with: The new query is: <query>
                Your reasoning:
                """.trimIndent() + "\n"

        private val DEFAULT_MAIN_IRCOT =
            pythonIndentedPrompt(
                """
                You are an expert knowledge assistant using iterative retrieval with chain-of-thought reasoning.

                Current Question: {current_query}

                Available Knowledge Context:
                {context}

                Previous Thoughts: {previous_thoughts}

                Step {step}: Please think step by step about what additional information you need to answer the question completely and accurately.

                Instructions:
                1. Analyze the current knowledge context and the question
                2. Consider the initial analysis from noagent mode (if available in previous thoughts)
                3. Think about what information might be missing or unclear
                4. If you have enough information to answer, in the end of your response, write "So the answer is:" followed by your final answer
                5. If you need more information, in the end of your response, write a specific query begin with "The new query is:" to retrieve additional relevant information
                6. Be specific and focused in your reasoning
                7. Build upon the initial analysis to provide deeper insights

                Your reasoning:
                """.trimIndent(),
                indent = 28,
                indentBlankLines = true,
            )

        private fun pythonIndentedPrompt(
            template: String,
            indent: Int,
            indentBlankLines: Boolean = false,
        ): String {
            val margin = " ".repeat(indent)
            return template.lineSequence().joinToString(separator = "\n", prefix = "\n", postfix = "\n$margin") { line ->
                if (line.isNotEmpty() || indentBlankLines) margin + line else line
            }
        }

        private val ANSWER_PLACEHOLDERS = Regex("""\{\{|}}|\{([^{}]+)}|[{}]""")

        private fun renderAnswerPrompt(
            template: String,
            question: String,
            context: String,
        ): String =
            ANSWER_PLACEHOLDERS.replace(template) { match ->
                when (match.value) {
                    "{{" -> "{"
                    "}}" -> "}"
                    "{question}" -> question
                    "{context}" -> context
                    "{", "}" -> throw IllegalArgumentException("Unmatched brace in retrieval answer prompt")
                    else -> throw IllegalArgumentException("Unknown variable '${match.groupValues[1]}' in retrieval answer prompt")
                }
            }

        private fun renderContextPrompt(
            template: String,
            variables: Map<String, String>,
        ): String =
            PROMPT_PLACEHOLDERS.replace(template) { match ->
                when (match.value) {
                    "{{" -> "{"
                    "}}" -> "}"
                    else -> variables[match.groupValues[1]] ?: match.value
                }
            }

        fun createAndBuild(
            datasetName: String,
            graphPath: String,
            recallPaths: Int,
            schemaPath: String,
            topK: Int,
            mode: String,
            config: ConfigManager,
            rootDir: Path = Path.of("."),
            chunkPathOverride: Path? = null,
        ): KTRetriever {
            require(datasetName.isNotBlank() && graphPath.isNotBlank() && schemaPath.isNotBlank()) {
                "datasetName, graphPath, and schemaPath must be non-blank"
            }
            require(topK >= 0) { "topK must be >= 0, but was $topK" }

            config.createOutputDirectories()

            val embedder = RetrieverEmbedderFactory.fromConfig(config = config)
            val builder = IndexBuilder(datasetName, config, rootDir, embedder)
            val queryNlp = QueryNlpFactory.create(config = config, rootDir = rootDir)

            val defaultChunks = builder.resolvePath("${config.output.chunksDir}/$datasetName.txt")
            val chunkPath = chunkPathOverride ?: defaultChunks
            val (relationships, chunks) =
                withArtifactLock(chunkPath, shared = true) {
                    val existingChunks = if (chunkPath.exists()) chunkPath else defaultChunks
                    builder.loadRelationships(builder.resolvePath(graphPath)) to builder.loadChunks(existingChunks)
                }
            val pythonSearch =
                if (config.retrieval.strategy.algorithm == "python" && config.retrieval.enableReranking) {
                    // Python's constructor uses 5 as the sentinel for the configured candidate budget.
                    val candidateLimit = if (topK == 5) config.retrieval.topK else topK

                    fun buildSearch(
                        activeEmbedder: TextEmbedder,
                        fallback: (() -> PythonGraphSearch)? = null,
                    ): PythonGraphSearch {
                        val vectorBuilder =
                            if (activeEmbedder ===
                                embedder
                            ) {
                                builder
                            } else {
                                IndexBuilder(datasetName, config, rootDir, activeEmbedder)
                            }
                        return PythonGraphSearch(
                            relationships,
                            chunks,
                            candidateLimit.coerceAtLeast(0),
                            recallPaths,
                            activeEmbedder,
                            preserveNodeIdentity = graphPath.endsWith(".graphml", ignoreCase = true),
                            fallbackSearch = fallback,
                            loadVectors = vectorBuilder::preparePythonVectors,
                        )
                    }

                    if (embedder is OpenAiTextEmbedder) {
                        val fallback by lazy {
                            PythonGraphSearch(
                                relationships,
                                chunks,
                                candidateLimit.coerceAtLeast(0),
                                recallPaths,
                                embedder.fallback,
                                preserveNodeIdentity = graphPath.endsWith(".graphml", ignoreCase = true),
                                loadVectors = { texts -> texts.associateWith(embedder.fallback::embed) },
                            )
                        }
                        try {
                            buildSearch(embedder.strictEmbedder()) { fallback }
                        } catch (error: RemoteEmbeddingUnavailable) {
                            logger.warn(error) { "Using hash embeddings for this retrieval session." }
                            fallback
                        }
                    } else {
                        buildSearch(embedder)
                    }
                } else {
                    null
                }
            val triples = if (pythonSearch == null) builder.loadTriples(relationships) else emptyList()
            val adjacency = builder.buildAdjacency(triples)
            val tripleOrdinal = triples.withIndex().associate { (index, record) -> record to index }
            val chunkRecords = chunks.entries.map { (chunkId, text) -> RetrievalChunk(id = chunkId, text = text) }

            val tripleIndex =
                if (pythonSearch == null) {
                    val vectors = builder.prepareTripleVectors(triples, embedder)
                    builder.buildSemanticIndex(
                        items = triples,
                        textSelector = { it.searchableText },
                        vectorSelector = vectors::getValue,
                        embedder = embedder,
                    )
                } else {
                    null
                }
            val chunkIndex =
                if (pythonSearch == null) {
                    val vectors = builder.prepareChunkVectors(chunkRecords, embedder)
                    builder.buildSemanticIndex(
                        items = chunkRecords,
                        textSelector = { it.text },
                        vectorSelector = vectors::getValue,
                        embedder = embedder,
                    )
                } else {
                    null
                }
            val strategyTag = tripleIndex?.strategyTag ?: "python"

            logger.info {
                "Built retrieval indices for '$datasetName' with ${relationships.size} triples and ${chunks.size} chunks"
            }

            return KTRetriever(
                datasetName = datasetName,
                graphPath = graphPath,
                recallPaths = recallPaths,
                schemaPath = schemaPath,
                topK = topK,
                mode = mode,
                config = config,
                rootDir = rootDir,
                tripleRecords = triples,
                adjacencyByNode = adjacency,
                tripleVectorIndex = tripleIndex,
                tripleOrdinalByRecord = tripleOrdinal,
                chunkRecords = chunkRecords,
                chunkVectorIndex = chunkIndex,
                chunkById = chunks,
                vectorStrategyTag = strategyTag,
                queryNlp = queryNlp,
                pythonSearch = pythonSearch,
            )
        }
    }

    fun processRetrievalResults(
        question: String,
        involvedTypes: Map<String, List<String>> = emptyMap(),
    ): Pair<Map<String, Any>, Double> {
        val startNs = System.nanoTime()
        if (pythonSearch != null) {
            val result =
                pythonSearch.search(
                    question = question,
                    keywords = queryNlp.analyze(question).normalizedKeywordSet(),
                    nodeTypes = involvedTypes["nodes"].orEmpty(),
                    outputLimit = topK,
                )
            return result to ((System.nanoTime() - startNs) / 1_000_000_000.0)
        }
        val normalizedTopK = topK
        val vectorSearchK =
            config.retrieval.faiss.searchK
                .coerceAtLeast(normalizedTopK)
        val vectorEnabled = config.retrieval.enableReranking
        val nlpAnalysis = queryNlp.analyze(question)
        val enhancedQuestion =
            if (config.retrieval.enableQueryEnhancement) {
                nlpAnalysis.enhancedQuestion(question)
            } else {
                question
            }
        val strategyConfig = config.retrieval.strategy
        val enabledStrategies = strategyConfig.enabled.map { it.lowercase(Locale.ROOT) }.toSet()
        val normalizedQuestionKeywords =
            nlpAnalysis
                .normalizedKeywordSet()
                .ifEmpty { tokenize(question) }
        val typeFilteredTriples = filterTriplesByInvolvedTypes(tripleRecords, involvedTypes)
        val retrievalPool = typeFilteredTriples.ifEmpty { tripleRecords }

        val seedTriples =
            rankedItems(
                items = retrievalPool,
                questionKeywords = normalizedQuestionKeywords,
                topLimit = minOf(vectorSearchK, retrievalPool.size.coerceAtLeast(1)),
                textSelector = { record -> record.searchableText },
            )
        val expandedTriples = expandTriplesFromSeeds(seedTriples, retrievalPool).ifEmpty { seedTriples }
        val tripleStrategies =
            executeStrategies(
                strategyDefinitions =
                    listOf(
                        "lexical_triple" to {
                            retrievalPool.associateWith { record ->
                                keywordMatchCount(record.searchableText, normalizedQuestionKeywords).toDouble()
                            }
                        },
                        "semantic_triple" to {
                            if (!vectorEnabled) {
                                emptyMap()
                            } else {
                                vectorSearchScoresForTriples(
                                    question = enhancedQuestion,
                                    searchLimit = vectorSearchK,
                                    allowedTriples = retrievalPool,
                                )
                            }
                        },
                        "path_expand" to {
                            if (!config.retrieval.enableHighRecall) {
                                emptyMap()
                            } else {
                                val seedSet = seedTriples.toSet()
                                expandedTriples.associateWith { triple ->
                                    if (triple in seedSet) 1.0 else 0.6
                                }
                            }
                        },
                        "community_triple" to {
                            retrievalPool
                                .filter { record ->
                                    record.relation.lowercase(Locale.ROOT) in COMMUNITY_RELATIONS
                                }.associateWith { record ->
                                    0.4 + keywordMatchCount(record.searchableText, normalizedQuestionKeywords).toDouble()
                                }
                        },
                    ),
                enabledStrategies = enabledStrategies,
                enableParallel = strategyConfig.enableParallel,
                timeoutMs = strategyConfig.timeoutMs,
                maxConcurrency = strategyConfig.maxConcurrency,
            )
        val fusedTripleScores = fuseScores(tripleStrategies, strategyConfig.weights)
        val selectedTripleRankings =
            fusedTripleScores.entries
                .map { (record, fused) ->
                    ScoredTriple(
                        record = record,
                        score = fused.score,
                        ordinal = tripleOrdinalByRecord[record] ?: Int.MAX_VALUE,
                    )
                }.sortedWith(
                    compareByDescending<ScoredTriple> { value -> value.score }
                        .thenBy { value -> value.ordinal },
                ).take(normalizedTopK)
        val selectedTripleRaw =
            selectedTripleRankings
                .map { ranking -> ranking.record }
                .filterNot { record -> record.relation.lowercase(Locale.ROOT) in EXCLUDED_OUTPUT_RELATIONS }
        val selectedTripleFormatted =
            selectedTripleRaw.map { record ->
                val score = selectedTripleRankings.firstOrNull { ranking -> ranking.record == record }?.score ?: 0.0
                formatTripleWithScore(record, score)
            }

        val chunkIdsFromTriples =
            linkedSetOf<String>().apply {
                selectedTripleRankings.forEach { ranking ->
                    val record = ranking.record
                    record.chunkIds.forEach { chunkId ->
                        if (chunkId in chunkById) {
                            add(chunkId)
                        }
                    }
                }
            }

        val chunkVectorRankings =
            run {
                val bridgeChunkScores =
                    selectedTripleRankings
                        .flatMap { ranking ->
                            ranking.record.chunkIds.map { chunkId -> chunkId to ranking.score }
                        }.groupBy(keySelector = { pair -> pair.first }, valueTransform = { pair -> pair.second })
                        .mapValues { (_, values) -> values.sum() }
                val chunkStrategies =
                    executeStrategies(
                        strategyDefinitions =
                            listOf(
                                "lexical_chunk" to {
                                    chunkRecords.associate { chunk ->
                                        chunk.id to keywordMatchCount(chunk.text, normalizedQuestionKeywords).toDouble()
                                    }
                                },
                                "semantic_chunk" to {
                                    if (!vectorEnabled) {
                                        emptyMap()
                                    } else {
                                        chunkVectorIndex
                                            ?.search(enhancedQuestion, vectorSearchK)
                                            .orEmpty()
                                            .associate { hit -> hit.item.id to hit.score }
                                    }
                                },
                                "triple_chunk_bridge" to {
                                    bridgeChunkScores
                                },
                            ),
                        enabledStrategies = enabledStrategies,
                        enableParallel = strategyConfig.enableParallel,
                        timeoutMs = strategyConfig.timeoutMs,
                        maxConcurrency = strategyConfig.maxConcurrency,
                    )

                val fusedChunkScores = fuseScores(chunkStrategies, strategyConfig.weights)
                if (fusedChunkScores.isEmpty()) {
                    rankedItems(
                        items = chunkRecords,
                        questionKeywords = normalizedQuestionKeywords,
                        topLimit = normalizedTopK,
                        textSelector = { chunk -> chunk.text },
                    ).map { chunk ->
                        ChunkRanking(
                            chunkId = chunk.id,
                            score = keywordMatchCount(chunk.text, normalizedQuestionKeywords).toDouble(),
                        )
                    }
                } else {
                    fusedChunkScores.entries
                        .filter { (chunkId, _) -> chunkId in chunkById }
                        .sortedWith(
                            compareByDescending<Map.Entry<String, FusedScore>> { entry -> entry.value.score }
                                .thenBy { entry -> entry.key },
                        ).take(normalizedTopK)
                        .map { entry -> ChunkRanking(chunkId = entry.key, score = entry.value.score) }
                }
            }

        val chunkRetrievalIds =
            linkedSetOf<String>().apply {
                chunkVectorRankings.forEach { ranking ->
                    if (ranking.chunkId in chunkById) {
                        add(ranking.chunkId)
                    }
                }
            }

        val allChunkIds =
            linkedSetOf<String>().apply {
                addAll(chunkRetrievalIds)
                addAll(chunkIdsFromTriples)
            }
        val chunkIdList = allChunkIds.toList()
        val chunkContents =
            chunkIdList.map { chunkId ->
                chunkById[chunkId].orEmpty()
            }
        val chunkRetrievalResults =
            chunkVectorRankings.map { ranking ->
                val content = chunkById[ranking.chunkId].orEmpty()
                val preview = content.take(200) + if (content.length > 200) "..." else ""
                val formattedScore = String.format(Locale.US, "%.3f", ranking.score)
                "[Chunk ${ranking.chunkId}] $preview [score: $formattedScore]"
            }

        val retrievalTime = (System.nanoTime() - startNs).toDouble() / 1_000_000_000.0
        logger.info { "retrieval time: ${String.format(Locale.US, "%.4f", retrievalTime)}" }

        val retrievalResults =
            mapOf(
                "triples" to selectedTripleFormatted,
                "chunk_ids" to chunkIdList,
                "chunk_contents" to chunkContents,
                "chunk_retrieval_results" to chunkRetrievalResults,
            )

        return retrievalResults to retrievalTime
    }

    fun enhanceQuery(question: String): String = queryNlp.analyze(question).enhancedQuestion(question)

    fun extractQueryEntities(question: String): List<String> = queryNlp.analyze(question).entities

    fun extractQueryKeywords(question: String): List<String> = queryNlp.analyze(question).normalizedKeywordSet().toList()

    fun buildKnowledgeContext(
        triples: List<String>,
        chunks: List<String>,
        tripleLimit: Int = 20,
        chunkLimit: Int = 10,
        chunkSeparator: String = "\n",
    ): String =
        renderKnowledgeContext(
            triples = triples.take(tripleLimit),
            chunks = chunks.take(chunkLimit),
            chunkSeparator = chunkSeparator,
        )

    fun generatePrompt(
        question: String,
        context: String,
    ): String {
        val templates = config.prompts["retrieval"].orEmpty()
        val template =
            when (datasetName) {
                "novel" -> templates["novel_chs"] ?: templates["novel"] ?: DEFAULT_CHINESE_NOVEL_ANSWER
                "novel_eng" -> templates["novel_eng"] ?: DEFAULT_ENGLISH_NOVEL_ANSWER
                else -> templates["general"] ?: DEFAULT_ANSWER_PROMPT
            }
        return renderAnswerPrompt(template, question, context)
    }

    fun generateIrcotPrompt(
        currentQuery: String,
        context: String,
        previousThoughts: String,
        step: Int,
        originalQuestion: String = currentQuery,
        promptSource: IrcotPromptSource = IrcotPromptSource.BACKEND,
    ): String {
        val templates = config.prompts["retrieval"].orEmpty()
        val template =
            when (promptSource) {
                IrcotPromptSource.BACKEND -> templates["ircot_backend"] ?: templates["ircot"] ?: DEFAULT_BACKEND_IRCOT
                IrcotPromptSource.MAIN -> templates["ircot_main"] ?: DEFAULT_MAIN_IRCOT
            }

        return renderContextPrompt(
            template,
            mapOf(
                "current_query" to currentQuery,
                "current_iteration_query" to currentQuery,
                "original_question" to originalQuestion,
                "context" to context,
                "previous_thoughts" to previousThoughts,
                "step" to step.toString(),
            ),
        )
    }

    private fun <T> executeStrategies(
        strategyDefinitions: List<Pair<String, () -> Map<T, Double>>>,
        enabledStrategies: Set<String>,
        enableParallel: Boolean,
        timeoutMs: Long,
        maxConcurrency: Int,
    ): List<StrategyScore<T>> {
        val active =
            strategyDefinitions.filter { (strategyName, _) ->
                strategyName.lowercase(Locale.ROOT) in enabledStrategies
            }
        if (active.isEmpty()) {
            return emptyList()
        }

        return if (!enableParallel || active.size == 1) {
            active.map { (strategyName, strategyFn) ->
                val scores =
                    runCatching { strategyFn() }
                        .getOrElse { error ->
                            logger.warn(error) { "Retriever strategy '$strategyName' failed in sequential mode." }
                            emptyMap()
                        }
                StrategyScore(strategy = strategyName, scores = scores)
            }
        } else {
            runBlocking {
                val semaphore = Semaphore(maxConcurrency.coerceAtLeast(1))
                active
                    .map { (strategyName, strategyFn) ->
                        async(Dispatchers.IO) {
                            semaphore.withPermit {
                                val scores =
                                    withTimeoutOrNull(timeoutMs) {
                                        runCatching { strategyFn() }
                                            .getOrElse { error ->
                                                logger.warn(error) { "Retriever strategy '$strategyName' failed." }
                                                emptyMap()
                                            }
                                    } ?: run {
                                        logger.warn {
                                            "Retriever strategy '$strategyName' timed out after ${timeoutMs}ms."
                                        }
                                        emptyMap()
                                    }
                                StrategyScore(strategy = strategyName, scores = scores)
                            }
                        }
                    }.awaitAll()
            }
        }
    }

    private fun <T> fuseScores(
        strategyScores: List<StrategyScore<T>>,
        weights: Map<String, Double>,
    ): Map<T, FusedScore> {
        if (strategyScores.isEmpty()) {
            return emptyMap()
        }

        val fused = linkedMapOf<T, Double>()
        val contributingStrategies = linkedMapOf<T, MutableSet<String>>()
        val dominantContributions = linkedMapOf<T, Pair<String, Double>>()

        strategyScores.forEach { strategyScore ->
            if (strategyScore.scores.isEmpty()) {
                return@forEach
            }
            val normalized = normalizeScores(strategyScore.scores)
            val weight = weights[strategyScore.strategy] ?: 1.0
            if (weight <= 0.0) {
                return@forEach
            }
            normalized.forEach { (item, score) ->
                if (score <= 0.0) {
                    return@forEach
                }
                val weighted = score * weight
                fused[item] = (fused[item] ?: 0.0) + weighted
                contributingStrategies.getOrPut(item) { linkedSetOf() }.add(strategyScore.strategy)
                val previous = dominantContributions[item]
                if (previous == null || weighted > previous.second ||
                    (weighted == previous.second && strategyScore.strategy < previous.first)
                ) {
                    dominantContributions[item] = strategyScore.strategy to weighted
                }
            }
        }

        return fused.mapValues { (item, score) ->
            FusedScore(
                score = score,
                strategies = contributingStrategies[item].orEmpty(),
                dominantStrategy = dominantContributions[item]?.first.orEmpty(),
            )
        }
    }

    private fun <T> normalizeScores(scores: Map<T, Double>): Map<T, Double> {
        if (scores.isEmpty()) {
            return emptyMap()
        }
        val positives = scores.filterValues { value -> value.isFinite() && value > 0.0 }
        if (positives.isEmpty()) {
            return emptyMap()
        }
        val maxScore = positives.values.maxOrNull() ?: return emptyMap()
        if (maxScore <= 0.0) {
            return emptyMap()
        }
        return positives.mapValues { (_, value) -> value / maxScore }
    }

    private fun filterTriplesByInvolvedTypes(
        records: List<TripleRecord>,
        involvedTypes: Map<String, List<String>>,
    ): List<TripleRecord> {
        val nodeFilters = normalizeFilters(involvedTypes["nodes"])
        val relationFilters = normalizeFilters(involvedTypes["relations"])
        val attributeFilters = normalizeFilters(involvedTypes["attributes"])
        if (nodeFilters.isEmpty() && relationFilters.isEmpty() && attributeFilters.isEmpty()) {
            return records
        }

        return records.filter { record ->
            val nodeMatch =
                nodeFilters.isNotEmpty() && matchesNodeFilter(record, nodeFilters)
            val relationMatch =
                relationFilters.isNotEmpty() &&
                    relationFilters.any { filter -> record.relation.lowercase().contains(filter) }
            val attributeMatch =
                attributeFilters.isNotEmpty() && matchesAttributeFilter(record, attributeFilters)

            nodeMatch || relationMatch || attributeMatch
        }
    }

    private fun matchesNodeFilter(
        record: TripleRecord,
        nodeFilters: Set<String>,
    ): Boolean {
        val candidates =
            listOf(
                record.sourceLabel,
                record.targetLabel,
                record.source,
                record.target,
                record.sourceProperties["schema_type"].orEmpty(),
                record.targetProperties["schema_type"].orEmpty(),
            ).map { value -> value.lowercase() }

        return nodeFilters.any { filter ->
            candidates.any { candidate -> candidate.contains(filter) }
        }
    }

    private fun matchesAttributeFilter(
        record: TripleRecord,
        attributeFilters: Set<String>,
    ): Boolean {
        val candidates =
            buildList {
                addAll(record.sourceProperties.keys)
                addAll(record.sourceProperties.values)
                addAll(record.targetProperties.keys)
                addAll(record.targetProperties.values)
            }.map { value -> value.lowercase() }

        return attributeFilters.any { filter ->
            candidates.any { candidate -> candidate.contains(filter) }
        }
    }

    private fun expandTriplesFromSeeds(
        seedTriples: List<TripleRecord>,
        retrievalPool: List<TripleRecord>,
    ): List<TripleRecord> {
        if (seedTriples.isEmpty()) {
            return emptyList()
        }

        val pooledSet = retrievalPool.toSet()
        val collected = linkedSetOf<TripleRecord>()
        val visitedNodes = mutableSetOf<String>()
        var frontier =
            seedTriples
                .flatMap { seed -> listOf(seed.source, seed.target) }
                .toMutableSet()

        seedTriples.forEach { seed -> collected.add(seed) }
        visitedNodes.addAll(frontier)

        val hops = (recallPaths.coerceAtLeast(1) - 1)
        repeat(hops) {
            if (frontier.isEmpty()) {
                return@repeat
            }

            val nextFrontier = mutableSetOf<String>()
            frontier.forEach { node ->
                adjacencyByNode[node].orEmpty().forEach { candidate ->
                    if (candidate !in pooledSet) {
                        return@forEach
                    }
                    collected.add(candidate)
                    if (candidate.source !in visitedNodes) {
                        nextFrontier.add(candidate.source)
                    }
                    if (candidate.target !in visitedNodes) {
                        nextFrontier.add(candidate.target)
                    }
                }
            }
            frontier = nextFrontier
            visitedNodes.addAll(nextFrontier)
        }

        return collected.toList()
    }

    private fun vectorSearchScoresForTriples(
        question: String,
        searchLimit: Int,
        allowedTriples: List<TripleRecord>,
    ): Map<TripleRecord, Double> {
        val allowed = allowedTriples.toSet()
        return tripleVectorIndex
            ?.search(question, searchLimit)
            .orEmpty()
            .asSequence()
            .filter { hit -> hit.item in allowed }
            .associate { hit -> hit.item to hit.score }
    }

    private fun formatTripleWithScore(
        triple: TripleRecord,
        score: Double,
    ): String {
        val formattedScore = String.format(Locale.US, "%.3f", score)
        return "${triple.contextFormat} [score: $formattedScore]"
    }

    private fun keywordMatchCount(
        text: String,
        questionKeywords: Set<String>,
    ): Int {
        if (questionKeywords.isEmpty()) {
            return 0
        }

        val normalizedText = text.lowercase()
        return questionKeywords.count { keyword -> keyword in normalizedText }
    }

    private fun normalizeFilters(rawValues: List<String>?): Set<String> =
        rawValues
            .orEmpty()
            .asSequence()
            .map { value -> value.trim().lowercase() }
            .filter { value -> value.isNotBlank() }
            .toSet()

    private fun tokenize(input: String): Set<String> {
        val tokenRegex = Regex("[\\p{L}\\p{N}_]{2,}")
        return tokenRegex.findAll(input.lowercase()).map { it.value }.toSet()
    }

    private fun <T> rankedItems(
        items: List<T>,
        questionKeywords: Set<String>,
        topLimit: Int,
        textSelector: (T) -> String = { it.toString() },
    ): List<T> {
        if (items.isEmpty()) {
            return emptyList()
        }

        val scored =
            items.mapIndexed { index, item ->
                val text = textSelector(item).lowercase()
                val score = if (questionKeywords.isEmpty()) 0 else questionKeywords.count { keyword -> keyword in text }
                Triple(item, score, index)
            }

        val sorted =
            scored.sortedWith(
                compareByDescending<Triple<T, Int, Int>> { it.second }
                    .thenBy { it.third },
            )

        val selected =
            if (sorted.any { it.second > 0 }) {
                sorted.take(topLimit)
            } else {
                sorted.take(minOf(topLimit, sorted.size))
            }

        return selected.map { it.first }
    }

    private fun resolvePath(path: String): Path {
        val candidate = Path.of(path)
        return if (candidate.isAbsolute) candidate else rootDir.resolve(candidate)
    }
}

private class IndexBuilder(
    private val datasetName: String,
    private val config: ConfigManager,
    private val rootDir: Path,
    private val embedder: TextEmbedder,
) {
    private val logger = KotlinLogging.logger {}
    private val mapper = ObjectMapper().registerKotlinModule()
    private val cacheModelTag = embedder.modelTag
    private val tripleCacheFileName = "triple_embedding_cache.json"
    private val chunkCacheFileName = "chunk_embedding_cache.json"
    private val tripleCacheNpzFileName = "triple_embedding_cache.npz"
    private val chunkCacheNpzFileName = "chunk_embedding_cache.npz"

    fun loadRelationships(graphFile: Path): List<GraphRelationship> {
        if (!graphFile.exists()) {
            return emptyList()
        }

        return runCatching {
            GraphArtifactCodec.read(graphFile, mapper)
        }.getOrElse { error ->
            logger.warn(error) { "Failed to load graph relationships from $graphFile" }
            emptyList()
        }
    }

    fun loadTriples(relationships: List<GraphRelationship>): List<TripleRecord> =
        relationships.map { relationship ->
            val source =
                relationship.startNode.properties["name"]
                    ?.toString()
                    ?.takeIf { value -> value.isNotBlank() }
                    ?: relationship.startNode.label
            val target =
                relationship.endNode.properties["name"]
                    ?.toString()
                    ?.takeIf { value -> value.isNotBlank() }
                    ?: relationship.endNode.label
            TripleRecord(
                source = source,
                relation = relationship.relation,
                target = target,
                sourceLabel = relationship.startNode.label,
                targetLabel = relationship.endNode.label,
                sourceProperties = relationship.startNode.properties.toStringValueMap(),
                targetProperties = relationship.endNode.properties.toStringValueMap(),
            )
        }

    fun loadChunks(chunkFile: Path): Map<String, String> {
        if (!chunkFile.exists()) {
            return emptyMap()
        }

        val map = linkedMapOf<String, String>()
        chunkFile.readLines().forEach { line ->
            if (!line.startsWith("id:")) {
                return@forEach
            }

            val idPart = line.substringAfter("id:").substringBefore('\t').trim()
            if (idPart.isBlank()) {
                return@forEach
            }

            val chunkContent =
                if ("\tChunk:" in line) {
                    line.substringAfter("\tChunk:").removePrefix(" ").trimEnd()
                } else {
                    line.substringAfter("Chunk:", "").removePrefix(" ").trimEnd()
                }

            map[idPart] = chunkContent
        }

        return map
    }

    fun buildAdjacency(records: List<TripleRecord>): Map<String, List<TripleRecord>> {
        if (records.isEmpty()) {
            return emptyMap()
        }

        val adjacency = linkedMapOf<String, MutableList<TripleRecord>>()
        records.forEach { record ->
            adjacency.getOrPut(record.source) { mutableListOf() }.add(record)
            adjacency.getOrPut(record.target) { mutableListOf() }.add(record)
        }
        return adjacency.mapValues { (_, value) -> value.toList() }
    }

    fun prepareTripleVectors(
        tripleRecords: List<TripleRecord>,
        embedder: TextEmbedder,
    ): Map<TripleRecord, FloatArray> =
        prepareLegacyVectors(tripleRecords, tripleCacheFileName, tripleCacheNpzFileName, embedder, { it.serialized }, { it.searchableText })

    fun prepareChunkVectors(
        chunkRecords: List<RetrievalChunk>,
        embedder: TextEmbedder,
    ): Map<RetrievalChunk, FloatArray> =
        prepareLegacyVectors(chunkRecords, chunkCacheFileName, chunkCacheNpzFileName, embedder, { it.id }, { it.text })

    private fun <T> prepareLegacyVectors(
        records: List<T>,
        metadataName: String,
        npzName: String,
        embedder: TextEmbedder,
        key: (T) -> String,
        text: (T) -> String,
    ): Map<T, FloatArray> =
        withArtifactLock(cacheDirectory()) {
            if (records.isEmpty()) return@withArtifactLock emptyMap()
            val cachePath = resolveCacheFile(metadataName)
            val npzPath = resolveCacheFile(npzName)
            val caching = config.retrieval.enableCaching
            val fingerprint =
                if (caching) {
                    val digest = MessageDigest.getInstance("SHA-256")
                    records.forEach { record ->
                        listOf(key(record), text(record)).forEach { field ->
                            val bytes = field.toByteArray(Charsets.UTF_8)
                            digest.update("${bytes.size}:".toByteArray(Charsets.UTF_8))
                            digest.update(bytes)
                        }
                    }
                    HexFormat.of().formatHex(digest.digest())
                } else {
                    null
                }
            val restored = if (caching) loadEmbeddingCache(cachePath, npzPath, fingerprint) else RestoredEmbeddingCache()
            val ambiguousKeys =
                records
                    .groupBy(key)
                    .filterValues { group -> group.map(text).distinct().size > 1 }
                    .keys
            val vectorsByKey = linkedMapOf<String, FloatArray>()
            var changed = false
            val vectors =
                records.associateWith { record ->
                    val baseKey = key(record)
                    val recordKey =
                        if (baseKey in ambiguousKeys) {
                            val bytes = MessageDigest.getInstance("SHA-256").digest(text(record).toByteArray(Charsets.UTF_8))
                            "$baseKey:${HexFormat.of().formatHex(bytes)}"
                        } else {
                            baseKey
                        }
                    val vector =
                        restored.vectors[recordKey]?.takeIf(::isValidEmbedding) ?: embedder.embed(text(record)).also {
                            changed = true
                        }
                    vectorsByKey[recordKey] = vector
                    vector
                }
            if (caching && (changed || restored.needsRepair || restored.vectors.keys != vectorsByKey.keys)) {
                saveEmbeddingCache(cachePath, npzPath, vectorsByKey, fingerprint)
            }
            vectors
        }

    fun preparePythonVectors(texts: List<String>): Map<String, FloatArray> =
        withArtifactLock(cacheDirectory()) {
            preparePythonVectors(texts, resolveCacheFile("python_embedding_cache.json"))
        }

    private fun preparePythonVectors(
        texts: List<String>,
        cachePath: Path,
    ): Map<String, FloatArray> {
        val batchSize = config.embeddings.batchSize.coerceAtLeast(1)
        if (texts.isEmpty()) return emptyMap()
        val npzPath = resolveCacheFile("python_embedding_cache.npz")
        val caching = config.retrieval.enableCaching
        val restored = if (caching) loadEmbeddingCache(cachePath, npzPath) else RestoredEmbeddingCache()
        val cached = restored.vectors
        val digest = MessageDigest.getInstance("SHA-256")
        val keyPrefix = "${embedder.modelTag}:${embedder.dimensions}\u0000".toByteArray(Charsets.UTF_8)
        val hex = HexFormat.of()
        val keys =
            texts.associateWith { text ->
                digest.update(keyPrefix)
                hex.formatHex(digest.digest(text.toByteArray(Charsets.UTF_8)))
            }
        val vectors = linkedMapOf<String, FloatArray>()
        val missing = mutableListOf<String>()
        keys.forEach { (text, key) ->
            val vector = cached[key]
            if (vector != null && isValidEmbedding(vector)) vectors[text] = vector else missing.add(text)
        }
        missing.chunked(batchSize).forEach { batch ->
            val embedded =
                try {
                    embedder.embedAll(batch).also { vectors ->
                        check(vectors.size == batch.size && vectors.all(::isValidEmbedding))
                    }
                } catch (error: InterruptedException) {
                    throw error
                } catch (error: CancellationException) {
                    throw error
                } catch (error: RemoteEmbeddingUnavailable) {
                    throw error
                } catch (error: Exception) {
                    logger.debug(error) { "Embedding batch failed. Retrying individual inputs." }
                    batch.map { text ->
                        try {
                            embedder.embed(text).takeIf(::isValidEmbedding)
                        } catch (error: InterruptedException) {
                            throw error
                        } catch (error: CancellationException) {
                            throw error
                        } catch (error: Exception) {
                            logger.warn(error) { "Skipping a text with an unavailable embedding." }
                            null
                        }
                    }
                }
            batch.zip(embedded).forEach { (text, vector) ->
                if (vector != null) vectors[text] = vector
            }
        }
        if (caching && vectors.isNotEmpty() && (missing.isNotEmpty() || cached.size != keys.size || restored.needsRepair)) {
            saveEmbeddingCache(cachePath, npzPath, vectors.entries.associate { (text, vector) -> keys.getValue(text) to vector })
        }
        return vectors
    }

    private fun isValidEmbedding(vector: FloatArray): Boolean = vector.size == embedder.dimensions && vector.all(Float::isFinite)

    private fun loadEmbeddingCache(
        cachePath: Path,
        cacheNpzPath: Path,
        expectedFingerprint: String? = null,
    ): RestoredEmbeddingCache {
        val metadata =
            if (cachePath.exists()) {
                runCatching {
                    mapper.readValue(cachePath.toFile(), EmbeddingCacheFile::class.java)
                }.getOrElse { error ->
                    logger.warn(error) { "Failed to load embedding cache from $cachePath. Rebuilding cache entries." }
                    return RestoredEmbeddingCache()
                }
            } else {
                null
            }

        if ((expectedFingerprint != null && metadata?.inputFingerprint != expectedFingerprint) ||
            (metadata != null && (metadata.modelTag != cacheModelTag || metadata.dimensions != embedder.dimensions))
        ) {
            logger.info { "Embedding cache metadata does not match the model or input at $cachePath. Rebuilding." }
            return RestoredEmbeddingCache()
        }

        if (cacheNpzPath.exists()) {
            val npzVectors =
                runCatching {
                    check(metadata?.npzSha256 == null || metadata.npzSha256 == fileSha256(cacheNpzPath)) {
                        "NPZ checksum does not match cache metadata"
                    }
                    NpzEmbeddingCache
                        .read(cacheNpzPath, embedder.dimensions)
                        .filterValues(::isValidEmbedding)
                }.getOrElse { error ->
                    logger.warn(error) { "Failed to restore NPZ embeddings from $cacheNpzPath. Trying JSON cache." }
                    emptyMap()
                }
            if (npzVectors.isNotEmpty()) {
                return RestoredEmbeddingCache(npzVectors, needsRepair = metadata?.npzSha256 == null)
            }
        }

        val vectors =
            metadata
                ?.vectors
                .orEmpty()
                .mapValues { (_, values) -> values.toFloatArray() }
                .filterValues(::isValidEmbedding)
        return RestoredEmbeddingCache(vectors, needsRepair = true)
    }

    private fun saveEmbeddingCache(
        cachePath: Path,
        cacheNpzPath: Path,
        vectorsByKey: Map<String, FloatArray>,
        inputFingerprint: String? = null,
    ) {
        val validVectors = vectorsByKey.filterValues(::isValidEmbedding)
        if (validVectors.isEmpty()) return

        runCatching {
            withStagedFile(cacheNpzPath) { stagedNpz ->
                withStagedFile(cachePath) { stagedJson ->
                    NpzEmbeddingCache.write(stagedNpz, validVectors, embedder.dimensions)
                    val metadata =
                        EmbeddingCacheFile(
                            modelTag = cacheModelTag,
                            dimensions = embedder.dimensions,
                            vectors = validVectors.mapValues { (_, vector) -> vector.toList() },
                            inputFingerprint = inputFingerprint,
                            npzSha256 = fileSha256(stagedNpz),
                        )
                    mapper.writerWithDefaultPrettyPrinter().writeValue(stagedJson.toFile(), metadata)
                    publishFilePair(stagedNpz, cacheNpzPath, stagedJson, cachePath)
                }
            }
        }.onFailure { error ->
            logger.warn(error) { "Failed to persist embedding cache to $cachePath" }
        }
    }

    private fun fileSha256(path: Path): String {
        val digest = MessageDigest.getInstance("SHA-256")
        Files.newInputStream(path).use { input ->
            val buffer = ByteArray(8192)
            while (true) {
                val size = input.read(buffer)
                if (size < 0) break
                digest.update(buffer, 0, size)
            }
        }
        return HexFormat.of().formatHex(digest.digest())
    }

    private fun cacheDirectory(): Path = resolvePath(config.retrieval.cacheDir).resolve(datasetName)

    private fun resolveCacheFile(fileName: String): Path = cacheDirectory().resolve(fileName)

    fun <T> buildSemanticIndex(
        items: List<T>,
        textSelector: (T) -> String,
        vectorSelector: ((T) -> FloatArray)? = null,
        embedder: TextEmbedder,
    ): SemanticVectorIndex<T> {
        if (items.isEmpty()) {
            return LocalVectorIndex.build(
                items = items,
                embedder = embedder,
                textSelector = textSelector,
                vectorSelector = vectorSelector,
            )
        }

        return runCatching {
            LuceneAnnIndex.build(
                items = items,
                embedder = embedder,
                textSelector = textSelector,
                vectorSelector = vectorSelector,
            )
        }.getOrElse { error ->
            logger.warn(error) { "Failed to initialize Lucene ANN index. Falling back to local vector index." }
            LocalVectorIndex.build(
                items = items,
                embedder = embedder,
                textSelector = textSelector,
                vectorSelector = vectorSelector,
            )
        }
    }

    fun resolvePath(path: String): Path {
        val candidate = Path.of(path)
        return if (candidate.isAbsolute) candidate else rootDir.resolve(candidate)
    }
}

private fun Map<String, Any?>.toStringValueMap(): Map<String, String> =
    entries.associate { (key, value) ->
        key to
            when (value) {
                is List<*> -> value.joinToString(", ") { item -> item?.toString().orEmpty() }
                null -> ""
                else -> value.toString()
            }
    }

internal fun renderKnowledgeContext(
    triples: List<String>,
    chunks: List<String>,
    chunkSeparator: String = "\n",
    final: Boolean = false,
): String {
    val prefix = if (final) "Final " else ""
    return "=== ${prefix}Triples ===\n" + triples.joinToString("\n") +
        "\n=== ${prefix}Chunks ===\n" + chunks.joinToString(chunkSeparator)
}
