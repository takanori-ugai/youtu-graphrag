package com.youtu.graphrag.server.api

import com.youtu.graphrag.server.api.contracts.QuestionResponse
import com.youtu.graphrag.server.api.contracts.ReasoningStep
import com.youtu.graphrag.shared.config.ConfigManager
import com.youtu.graphrag.shared.decomposer.GraphQ
import com.youtu.graphrag.shared.io.constructionChunkPath
import com.youtu.graphrag.shared.llm.LlmClient
import com.youtu.graphrag.shared.llm.LlmClientFactory
import com.youtu.graphrag.shared.retriever.IrcotPromptSource
import com.youtu.graphrag.shared.retriever.KTRetriever
import com.youtu.graphrag.shared.retriever.renderKnowledgeContext
import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import java.nio.file.Path
import java.util.Locale
import kotlin.io.path.exists
import kotlin.system.measureTimeMillis

class GraphArtifactNotFoundException(
    message: String,
) : RuntimeException(message)

data class QaStageUpdate(
    val stage: String,
    val payload: Map<String, Any?> = emptyMap(),
)

internal data class PreparedQaDataset(
    val schemaPath: Path,
    val graphq: GraphQ,
    val retriever: KTRetriever,
    val evidenceDataset: String? = null,
)

private data class SubQuestionRetrieval(
    val index: Int,
    val subQuestionText: String,
    val triples: List<String>,
    val triplesFormatted: List<String>,
    val chunkIds: List<String>,
    val chunkContents: Map<String, String>,
    val processingTime: Double,
)

private data class TripleEntry(
    val raw: String,
    val formatted: String,
)

class QuestionAnsweringService(
    private val config: ConfigManager,
    private val rootDir: Path = Path.of("."),
    private val llmClient: LlmClient = LlmClientFactory.fromEnvironment(),
    private val ircotPromptSource: IrcotPromptSource = IrcotPromptSource.BACKEND,
) {
    private val logger = KotlinLogging.logger {}

    private fun requireSafeDatasetName(datasetName: String): String {
        require(Regex("""^[\p{L}\p{N}_-]+$""").matches(datasetName)) {
            "Invalid dataset name"
        }
        return datasetName
    }

    suspend fun answerQuestion(
        datasetName: String,
        question: String,
        onQaUpdate: suspend (QaStageUpdate) -> Unit = {},
    ): QuestionResponse {
        val dataset = prepareDataset(datasetName)
        return answerQuestion(dataset, question, onQaUpdate)
    }

    internal suspend fun prepareDataset(datasetName: String): PreparedQaDataset =
        withContext(Dispatchers.IO) {
            val safeDatasetName = requireSafeDatasetName(datasetName)
            val cliDataset =
                if (ircotPromptSource == IrcotPromptSource.MAIN) {
                    config.getDatasetConfig(safeDatasetName)
                } else {
                    null
                }
            val configuredGraph = cliDataset?.graphOutput?.takeIf { it.isNotBlank() }
            val graphPath =
                if (configuredGraph != null) {
                    resolvePath(configuredGraph).takeIf { it.exists() }
                } else {
                    resolveGraphPathWithDemoFallback(safeDatasetName)
                } ?: throw GraphArtifactNotFoundException("Graph not found. Please construct graph first.")
            val defaultGraph = resolvePath("${config.output.graphsDir}/${safeDatasetName}_new.json")
            val evidenceDataset = if (configuredGraph == null && graphPath != defaultGraph) "demo" else safeDatasetName
            val schemaPath =
                cliDataset?.schemaPath?.takeIf { it.isNotBlank() }?.let(::resolvePath)
                    ?: resolveSchemaPath(evidenceDataset)
            val defaultChunks = resolvePath("${config.output.chunksDir}/$evidenceDataset.txt")
            val customChunks = constructionChunkPath(defaultGraph, defaultChunks, graphPath)
            val chunkPath = if (configuredGraph != null) customChunks else defaultChunks
            val retriever =
                KTRetriever.createAndBuild(
                    datasetName = evidenceDataset,
                    graphPath = graphPath.toAbsolutePath().toString(),
                    recallPaths = config.retrieval.recallPaths,
                    schemaPath = schemaPath.toAbsolutePath().toString(),
                    topK = config.retrieval.topKFilter,
                    mode = if (ircotPromptSource == IrcotPromptSource.BACKEND) "agent" else config.triggers.mode,
                    config = config,
                    rootDir = rootDir,
                    chunkPathOverride = chunkPath,
                )
            PreparedQaDataset(
                schemaPath.toAbsolutePath(),
                GraphQ(safeDatasetName, config, llmClient = llmClient),
                retriever,
                evidenceDataset.takeIf { it != safeDatasetName },
            )
        }

    internal suspend fun answerQuestion(
        dataset: PreparedQaDataset,
        question: String,
        onQaUpdate: suspend (QaStageUpdate) -> Unit = {},
    ): QuestionResponse {
        val (schemaPath, graphq, ktRetriever) = dataset
        val isBackend = ircotPromptSource == IrcotPromptSource.BACKEND
        val runIrcot = isBackend || (config.triggers.mode == "agent" && config.retrieval.agent.enableIrcot)
        val decomposition =
            withContext(Dispatchers.IO) {
                graphq.decompose(question, schemaPath.toString())
            }
        val subQuestions =
            parseSubQuestions(decomposition["sub_questions"])
                .ifEmpty { listOf(mapOf("sub-question" to question)) }
        val involvedTypes = parseInvolvedTypes(decomposition["involved_types"])
        val parallelSubquestions = shouldProcessSubquestionsInParallel(subQuestions.size)

        onQaUpdate(
            QaStageUpdate(
                stage = "decompose",
                payload =
                    mapOf(
                        "sub_questions_count" to subQuestions.size,
                        "sub_questions" to subQuestions.map { it["sub-question"].orEmpty() }.take(5),
                        "parallel_subquestions" to parallelSubquestions,
                    ),
            ),
        )

        val tripleEntriesByRaw = linkedMapOf<String, String>()
        val chunkById = mutableMapOf<String, String>()

        val reasoningSteps = mutableListOf<ReasoningStep>()

        val subQuestionRetrievals =
            retrieveSubQuestionResults(
                subQuestions = subQuestions,
                originalQuestion = question,
                involvedTypes = involvedTypes,
                ktRetriever = ktRetriever,
                parallelSubquestions = parallelSubquestions,
            )

        val mergedSubQuestionTriples = mutableListOf<TripleEntry>()
        subQuestionRetrievals.forEach { retrieval ->
            mergedSubQuestionTriples += zipTripleEntries(retrieval.triples, retrieval.triplesFormatted)
            mergeChunkEvidence(chunkById, retrieval.chunkIds, retrieval.chunkContents)
            val chunkPreview =
                if (isBackend) {
                    chunkById.entries
                        .asSequence()
                        .filterNot { (id, content) -> content == missingChunkContent(id) }
                        .take(3)
                        .map { it.value }
                        .toList()
                } else {
                    retrieval.chunkIds.mapNotNull(chunkById::get).take(3)
                }

            val step =
                ReasoningStep(
                    type = "sub_question",
                    question = retrieval.subQuestionText,
                    triples = retrieval.triplesFormatted.take(10),
                    triplesCount = retrieval.triples.size,
                    chunkContents = chunkPreview,
                    chunksCount = retrieval.chunkIds.size,
                    processingTime = retrieval.processingTime,
                )
            reasoningSteps.add(step)

            onQaUpdate(
                QaStageUpdate(
                    stage = "sub_question",
                    payload =
                        mapOf(
                            "index" to (retrieval.index + 1),
                            "total" to subQuestions.size,
                            "question" to retrieval.subQuestionText,
                            "triples_preview" to retrieval.triplesFormatted.distinct().take(5),
                            "triples_count" to step.triplesCount,
                            "chunks_count" to step.chunksCount,
                            "processing_time" to step.processingTime,
                        ),
                ),
            )
        }

        val topLimit = config.retrieval.topKFilter.coerceAtLeast(0)
        val uniqueTriples = mergedSubQuestionTriples.distinctBy { it.raw }
        val initialTripleEntries =
            if (isBackend) {
                uniqueTriples
            } else {
                rerankCliEvidence(uniqueTriples, question, topLimit, rerankAbove = 20) { it.formatted }
            }
        initialTripleEntries.forEach { entry ->
            tripleEntriesByRaw.putIfAbsent(entry.raw, entry.formatted)
        }

        if (!isBackend) {
            val selectedChunks =
                rerankCliEvidence(chunkById.entries.toList(), question, topLimit) { it.value }
            val trimmedChunkById = selectedChunks.associate { it.key to it.value }
            chunkById.clear()
            chunkById.putAll(trimmedChunkById)
        }

        val initialTriplesFormatted = tripleEntriesByRaw.values.toList()
        val initialChunks = chunkById.values.toList()
        val noInitialEvidence = !isBackend && initialTriplesFormatted.isEmpty() && initialChunks.isEmpty()
        val initialContext =
            evidenceContext(
                triples = if (noInitialEvidence) listOf(NO_RELEVANT_TRIPLES) else initialTriplesFormatted,
                chunks = if (noInitialEvidence) listOf(NO_RELEVANT_CHUNKS) else initialChunks,
            )
        val initialAnswer =
            generateAnswerWithFallback(
                prompt = ktRetriever.generatePrompt(question, initialContext),
                fallback = synthesizeAnswer(tripleEntriesByRaw.keys.toList(), initialChunks),
            )
        var finalAnswer = initialAnswer

        if (!isBackend) {
            reasoningSteps.add(
                ReasoningStep(
                    type = "initial_answer",
                    question = question,
                    triples = initialTriplesFormatted.take(10),
                    triplesCount = tripleEntriesByRaw.size,
                    chunkContents = initialChunks.take(3),
                    chunksCount = initialChunks.size,
                    thought = initialAnswer.take(300),
                ),
            )
        }

        if (runIrcot) {
            onQaUpdate(
                QaStageUpdate(
                    stage = "ircot_start",
                    payload = mapOf("message" to "Starting iterative reasoning"),
                ),
            )

            val thoughts =
                mutableListOf(
                    if (isBackend) "Initial: ${initialAnswer.takeCodePoints(200)}" else "Initial analysis (noagent mode): $initialAnswer",
                )
            var currentQuery = question
            val maxSteps = config.retrieval.agent.maxSteps

            for (stepIndex in 1..maxSteps) {
                var thought = ""
                val triplesSnapshotBefore = tripleEntriesByRaw.values.toList()
                val chunksSnapshotBefore = chunkById.values.toList()

                val stepElapsedMs =
                    measureTimeMillis {
                        val loopContext =
                            evidenceContext(
                                triples = withInitialFallback(triplesSnapshotBefore, noInitialEvidence),
                                chunks = chunksSnapshotBefore,
                            )
                        val previousThoughts = thoughts.joinToString(" | ").ifBlank { "None" }
                        val ircotPrompt =
                            ktRetriever.generateIrcotPrompt(
                                currentQuery = currentQuery,
                                originalQuestion = question,
                                context = loopContext,
                                previousThoughts = previousThoughts,
                                step = stepIndex,
                                promptSource = ircotPromptSource,
                            )
                        val heuristicFallback =
                            if (tripleEntriesByRaw.isNotEmpty() || chunksSnapshotBefore.isNotEmpty()) {
                                "So the answer is: ${synthesizeAnswer(tripleEntriesByRaw.keys.toList(), chunksSnapshotBefore)}"
                            } else {
                                "The new query is: ${buildFollowUpQuery(question, currentQuery, thoughts)}"
                            }
                        thought =
                            generateAnswerWithFallback(
                                prompt = ircotPrompt,
                                fallback = if (isBackend) "" else heuristicFallback,
                                maxAttempts = if (isBackend) 1 else 20,
                            )
                    }

                thoughts.add(if (isBackend) thought.takeCodePoints(400) else thought)

                val ircotStep =
                    ReasoningStep(
                        type = "ircot_step",
                        question = currentQuery,
                        triples = triplesSnapshotBefore.take(10),
                        triplesCount = triplesSnapshotBefore.size,
                        chunkContents = formatEvidenceChunks(chunksSnapshotBefore.take(3)),
                        chunksCount = chunksSnapshotBefore.size,
                        processingTime = stepElapsedMs / 1000.0,
                        thought = thought.take(300),
                    )
                reasoningSteps.add(ircotStep)

                onQaUpdate(
                    QaStageUpdate(
                        stage = "ircot",
                        payload =
                            mapOf(
                                "step" to stepIndex,
                                "max_steps" to maxSteps,
                                "current_query" to currentQuery,
                                "thought_preview" to thought.take(200),
                            ),
                    ),
                )

                extractFinalAnswer(thought)?.let { answer ->
                    finalAnswer = answer
                    break
                }

                val newQuery =
                    when {
                        containsNewQueryMarker(thought) -> extractNewQuery(thought, firstLineOnly = isBackend)
                        isBackend -> null
                        else -> thought
                    }
                if (newQuery.isNullOrBlank() || isRepeatedQuery(newQuery, currentQuery)) {
                    finalAnswer = finalAnswer.ifBlank { thought }
                    break
                }

                currentQuery = newQuery
                val (additionalRetrieval, _) =
                    try {
                        withContext(Dispatchers.IO) {
                            ktRetriever.processRetrievalResults(question = newQuery)
                        }
                    } catch (error: CancellationException) {
                        throw error
                    } catch (error: Exception) {
                        if (!isBackend) throw error
                        logger.warn(error) { "Iterative retrieval failed" }
                        break
                    }
                mergeRetrieval(
                    retrievalResults = additionalRetrieval,
                    tripleEntriesByRaw = tripleEntriesByRaw,
                    chunkById = chunkById,
                    prioritizeCurrent = isBackend,
                )
            }
        }

        val finalTriples = tripleEntriesByRaw.keys.toList().let { if (isBackend) it.take(BACKEND_TRIPLE_LIMIT) else it }
        val finalChunks = chunkById.values.toList().let { if (isBackend) it.take(BACKEND_CHUNK_LIMIT) else it }

        if (!isBackend && config.triggers.mode == "agent") {
            val finalContext =
                evidenceContext(
                    triples = withInitialFallback(tripleEntriesByRaw.values.toList(), noInitialEvidence),
                    chunks = finalChunks,
                    final = true,
                )
            finalAnswer =
                generateAnswerWithFallback(
                    prompt = ktRetriever.generatePrompt(question, finalContext),
                    fallback = finalAnswer.ifBlank { synthesizeAnswer(finalTriples, finalChunks) },
                )
        }

        logger.info { "Answered question with ${finalTriples.size} triples and ${finalChunks.size} chunks" }

        return QuestionResponse(
            answer = finalAnswer,
            subQuestions = subQuestions,
            retrievedTriples = finalTriples,
            evidenceDataset = dataset.evidenceDataset,
            retrievedChunks = formatEvidenceChunks(finalChunks),
            reasoningSteps = reasoningSteps,
            visualizationData =
                buildVisualizationData(
                    subQuestions = subQuestions,
                    reasoningSteps = reasoningSteps,
                    finalTriples = finalTriples,
                    finalChunks = finalChunks,
                ),
        )
    }

    private suspend fun generateAnswerWithFallback(
        prompt: String,
        fallback: String,
        maxAttempts: Int = 20,
    ): String {
        repeat(maxAttempts) {
            val response =
                try {
                    withContext(Dispatchers.IO) { llmClient.complete(prompt) }.trim()
                } catch (error: CancellationException) {
                    throw error
                } catch (error: Exception) {
                    logger.debug(error) { "Answer generation attempt failed" }
                    ""
                }
            if (response.isNotBlank()) {
                return response
            }
        }
        return fallback
    }

    private fun extractFinalAnswer(thought: String): String? {
        val marker = FINAL_ANSWER_MARKER
        val index = thought.indexOf(marker, ignoreCase = true)
        if (index < 0) {
            return null
        }

        val tail = thought.substring(index + marker.length)
        val newQueryIndex = tail.indexOf(NEW_QUERY_MARKER, ignoreCase = true)
        val answerBody =
            if (newQueryIndex >= 0) {
                tail.substring(0, newQueryIndex)
            } else {
                tail
            }

        val normalized =
            answerBody
                .lineSequence()
                .map { line -> line.trim() }
                .filter { line -> line.isNotBlank() }
                .joinToString(" ")
                .trim('"', '\'')
                .trim()

        return normalized.ifBlank { null }
    }

    private fun containsNewQueryMarker(thought: String): Boolean = thought.contains(NEW_QUERY_MARKER, ignoreCase = true)

    private fun extractNewQuery(
        thought: String,
        firstLineOnly: Boolean,
    ): String? {
        val marker = NEW_QUERY_MARKER
        val index = thought.indexOf(marker, ignoreCase = true)
        if (index < 0) {
            return null
        }

        val tail =
            thought
                .substring(index + marker.length)
                .replace("`", "")

        val query = if (firstLineOnly) tail.trim().lineSequence().first() else tail
        val normalized = query.trim().trim('"', '\'').trim()

        return normalized.ifBlank { null }
    }

    private fun isRepeatedQuery(
        candidate: String,
        currentQuery: String,
    ): Boolean = normalizeQuery(candidate) == normalizeQuery(currentQuery)

    private fun normalizeQuery(query: String): String =
        query
            .lowercase()
            .replace(Regex("\\s+"), " ")
            .trim()
            .trimEnd('.', '?', '!', ';', ':')

    private fun shouldProcessSubquestionsInParallel(subQuestionCount: Int): Boolean =
        subQuestionCount > 1 && config.retrieval.agent.enableParallelSubquestions

    private suspend fun retrieveSubQuestionResults(
        subQuestions: List<Map<String, String>>,
        originalQuestion: String,
        involvedTypes: Map<String, List<String>>,
        ktRetriever: KTRetriever,
        parallelSubquestions: Boolean,
    ): List<SubQuestionRetrieval> {
        if (!parallelSubquestions) {
            return subQuestions.mapIndexed { index, subQuestion ->
                retrieveSingleSubQuestion(
                    index = index,
                    subQuestion = subQuestion,
                    originalQuestion = originalQuestion,
                    involvedTypes = involvedTypes,
                    ktRetriever = ktRetriever,
                )
            }
        }

        return coroutineScope {
            subQuestions
                .mapIndexed { index, subQuestion ->
                    async(Dispatchers.Default) {
                        retrieveSingleSubQuestion(
                            index = index,
                            subQuestion = subQuestion,
                            originalQuestion = originalQuestion,
                            involvedTypes = involvedTypes,
                            ktRetriever = ktRetriever,
                        )
                    }
                }.awaitAll()
                .sortedBy { retrieval -> retrieval.index }
        }
    }

    private fun retrieveSingleSubQuestion(
        index: Int,
        subQuestion: Map<String, String>,
        originalQuestion: String,
        involvedTypes: Map<String, List<String>>,
        ktRetriever: KTRetriever,
    ): SubQuestionRetrieval {
        val subQuestionText = subQuestion["sub-question"].orEmpty().ifBlank { originalQuestion }
        val (retrievalResults, retrievalTime) =
            ktRetriever.processRetrievalResults(
                question = subQuestionText,
                involvedTypes = involvedTypes,
            )
        val triples = parseStringList(retrievalResults["triples"])
        val chunkIds = parseStringList(retrievalResults["chunk_ids"])

        return SubQuestionRetrieval(
            index = index,
            subQuestionText = subQuestionText,
            triples = triples,
            triplesFormatted = triples,
            chunkIds = chunkIds,
            chunkContents =
                readChunkEvidence(
                    chunkIds,
                    retrievalResults["chunk_contents_by_id"] ?: retrievalResults["chunk_contents"],
                ),
            processingTime = retrievalTime,
        )
    }

    private fun mergeRetrieval(
        retrievalResults: Map<String, Any>,
        tripleEntriesByRaw: MutableMap<String, String>,
        chunkById: MutableMap<String, String>,
        prioritizeCurrent: Boolean,
    ) {
        val triples = parseStringList(retrievalResults["triples"])
        val triplesFormatted = parseStringList(retrievalResults["triples_formatted"]).ifEmpty { triples }
        val chunkIds = parseStringList(retrievalResults["chunk_ids"])
        val chunkContents =
            readChunkEvidence(chunkIds, retrievalResults["chunk_contents_by_id"] ?: retrievalResults["chunk_contents"])

        if (prioritizeCurrent) {
            val previousTriples = tripleEntriesByRaw.toMap()
            val previousChunks = chunkById.toMap()
            tripleEntriesByRaw.clear()
            chunkById.clear()
            zipTripleEntries(triples, triplesFormatted).forEach { entry ->
                tripleEntriesByRaw.putIfAbsent(entry.raw, entry.formatted)
            }
            mergeChunkEvidence(chunkById, chunkIds, chunkContents)
            previousTriples.forEach { (key, value) -> tripleEntriesByRaw.putIfAbsent(key, value) }
            previousChunks.forEach { (key, value) -> chunkById.putIfAbsent(key, value) }
            return
        }
        zipTripleEntries(triples, triplesFormatted).forEach { entry ->
            tripleEntriesByRaw.putIfAbsent(entry.raw, entry.formatted)
        }
        mergeChunkEvidence(chunkById, chunkIds, chunkContents)
    }

    private fun synthesizeAnswer(
        triples: List<String>,
        chunks: List<String>,
    ): String {
        if (chunks.isNotEmpty()) {
            return chunks.first().take(400)
        }

        if (triples.isNotEmpty()) {
            return triples.first()
        }

        return "I do not have enough knowledge context to answer this question."
    }

    private fun evidenceContext(
        triples: List<String>,
        chunks: List<String>,
        final: Boolean = false,
    ): String =
        if (ircotPromptSource == IrcotPromptSource.BACKEND) {
            renderKnowledgeContext(
                triples = triples.take(BACKEND_TRIPLE_LIMIT),
                chunks = formatEvidenceChunks(chunks.take(BACKEND_CHUNK_LIMIT)),
                chunkSeparator = "\n---\n",
            )
        } else {
            renderKnowledgeContext(triples, chunks, final = final)
        }

    private fun formatEvidenceChunks(chunks: List<String>): List<String> =
        if (ircotPromptSource == IrcotPromptSource.BACKEND) {
            chunks.mapIndexed { index, content -> "[Chunk ${index + 1}] $content" }
        } else {
            chunks
        }

    private fun withInitialFallback(
        triples: List<String>,
        noInitialEvidence: Boolean,
    ): List<String> = if (noInitialEvidence && triples.isEmpty()) listOf(NO_RELEVANT_TRIPLES) else triples

    private fun buildFollowUpQuery(
        originalQuestion: String,
        currentQuery: String,
        thoughts: List<String>,
    ): String {
        val lastThought = thoughts.lastOrNull().orEmpty()
        val tokens = tokenize(originalQuestion).filter { token -> token !in tokenize(lastThought) }
        val refinement = tokens.take(5).joinToString(" ")

        if (refinement.isBlank()) {
            return currentQuery
        }

        return "$currentQuery $refinement".trim()
    }

    private fun tokenize(input: String): Set<String> {
        val tokenRegex = Regex("[\\p{L}\\p{N}_]{2,}")
        return tokenRegex.findAll(input.lowercase()).map { it.value }.toSet()
    }

    private fun zipTripleEntries(
        triples: List<String>,
        triplesFormatted: List<String>,
    ): List<TripleEntry> {
        if (triples.isEmpty()) {
            return emptyList()
        }

        return triples.mapIndexedNotNull { index, raw ->
            val rawNormalized = raw.trim()
            if (rawNormalized.isBlank()) {
                return@mapIndexedNotNull null
            }
            val formatted =
                triplesFormatted
                    .getOrNull(index)
                    ?.trim()
                    ?.takeIf { value -> value.isNotBlank() }
                    ?: rawNormalized
            TripleEntry(raw = rawNormalized, formatted = formatted)
        }
    }

    private fun buildVisualizationData(
        subQuestions: List<Map<String, String>>,
        reasoningSteps: List<ReasoningStep>,
        finalTriples: List<String>,
        finalChunks: List<String>,
    ): JsonObject {
        val subqueryGraph = buildSubqueryVisualization(subQuestions)
        val retrievedGraph = buildRetrievedGraphVisualization(finalTriples)
        val reasoningFlow = buildReasoningFlowVisualization(reasoningSteps)

        val triplesBySubquery = reasoningSteps.filter { it.type == "sub_question" }.map { it.triplesCount }

        return buildJsonObject {
            put("subqueries", subqueryGraph)
            put("knowledge_graph", retrievedGraph)
            put("reasoning_flow", reasoningFlow)
            put(
                "retrieval_details",
                buildJsonObject {
                    put("total_triples", JsonPrimitive(finalTriples.size))
                    put("total_chunks", JsonPrimitive(finalChunks.size))
                    put("sub_questions_count", JsonPrimitive(subQuestions.size))
                    put(
                        "triples_by_subquery",
                        buildJsonArray {
                            triplesBySubquery.forEach { count -> add(JsonPrimitive(count)) }
                        },
                    )
                },
            )
        }
    }

    private fun buildSubqueryVisualization(subQuestions: List<Map<String, String>>): JsonObject {
        val nodes =
            buildJsonArray {
                add(
                    buildJsonObject {
                        put("id", JsonPrimitive("original"))
                        put("name", JsonPrimitive("Original Question"))
                        put("category", JsonPrimitive("question"))
                        put("symbolSize", JsonPrimitive(40))
                    },
                )
                subQuestions.forEachIndexed { index, subQuestion ->
                    val subText = subQuestion["sub-question"].orEmpty()
                    add(
                        buildJsonObject {
                            put("id", JsonPrimitive("sub_$index"))
                            put("name", JsonPrimitive(subText.take(20) + if (subText.length > 20) "..." else ""))
                            put("category", JsonPrimitive("sub_question"))
                            put("symbolSize", JsonPrimitive(30))
                        },
                    )
                }
            }

        val links =
            buildJsonArray {
                subQuestions.forEachIndexed { index, _ ->
                    add(
                        buildJsonObject {
                            put("source", JsonPrimitive("original"))
                            put("target", JsonPrimitive("sub_$index"))
                            put("name", JsonPrimitive("decomposed to"))
                        },
                    )
                }
            }

        return buildJsonObject {
            put("nodes", nodes)
            put("links", links)
            put(
                "categories",
                buildJsonArray {
                    add(buildJsonObject { put("name", JsonPrimitive("question")) })
                    add(buildJsonObject { put("name", JsonPrimitive("sub_question")) })
                },
            )
        }
    }

    private fun buildRetrievedGraphVisualization(triples: List<String>): JsonObject {
        val nodes = mutableListOf<JsonObject>()
        val links = mutableListOf<JsonObject>()
        val seenNodes = mutableSetOf<String>()

        triples.take(10).forEach { tripleText ->
            val parsed = parseTriple(tripleText) ?: return@forEach
            val (source, relation, target) = parsed

            if (seenNodes.add(source)) {
                nodes.add(
                    buildJsonObject {
                        put("id", JsonPrimitive(source))
                        put("name", JsonPrimitive(source.take(20)))
                        put("category", JsonPrimitive("entity"))
                        put("symbolSize", JsonPrimitive(20))
                    },
                )
            }
            if (seenNodes.add(target)) {
                nodes.add(
                    buildJsonObject {
                        put("id", JsonPrimitive(target))
                        put("name", JsonPrimitive(target.take(20)))
                        put("category", JsonPrimitive("entity"))
                        put("symbolSize", JsonPrimitive(20))
                    },
                )
            }

            links.add(
                buildJsonObject {
                    put("source", JsonPrimitive(source))
                    put("target", JsonPrimitive(target))
                    put("name", JsonPrimitive(relation))
                },
            )
        }

        return buildJsonObject {
            put("nodes", JsonArray(nodes))
            put("links", JsonArray(links))
            put(
                "categories",
                buildJsonArray {
                    add(buildJsonObject { put("name", JsonPrimitive("entity")) })
                },
            )
        }
    }

    private fun buildReasoningFlowVisualization(reasoningSteps: List<ReasoningStep>): JsonObject {
        val stepsJson =
            buildJsonArray {
                reasoningSteps.forEachIndexed { index, step ->
                    add(
                        buildJsonObject {
                            put("step", JsonPrimitive(index + 1))
                            put("type", JsonPrimitive(step.type))
                            put("question", JsonPrimitive(step.question.take(50)))
                            put("triples_count", JsonPrimitive(step.triplesCount))
                            put("chunks_count", JsonPrimitive(step.chunksCount))
                            put("processing_time", JsonPrimitive(step.processingTime))
                        },
                    )
                }
            }

        val timelineJson =
            buildJsonArray {
                reasoningSteps.forEach { step -> add(JsonPrimitive(step.processingTime)) }
            }

        return buildJsonObject {
            put("steps", stepsJson)
            put("timeline", timelineJson)
        }
    }

    private fun parseTriple(triple: String): Triple<String, String, String>? {
        if (triple.startsWith("(")) {
            val body = triple.substringBeforeLast(" [score:").trimEnd()
            if (!body.endsWith(")")) return null
            val fields = mutableListOf<String>()
            var start = 1
            var depth = 0
            for (index in 1 until body.lastIndex) {
                when (body[index]) {
                    '[', '(', '{' -> {
                        depth++
                    }

                    ']', ')', '}' -> {
                        depth--
                    }

                    ',' -> {
                        if (depth == 0) {
                            fields.add(body.substring(start, index).trim())
                            start = index + 1
                        }
                    }
                }
            }
            fields.add(body.substring(start, body.lastIndex).trim())
            return if (fields.size == 3 && fields.all { it.isNotBlank() }) {
                Triple(fields[0], fields[1], fields[2])
            } else {
                null
            }
        }

        val quotedParts = Regex("\"([^\"]*)\"").findAll(triple).map { it.groupValues[1] }.toList()
        if (quotedParts.size == 3) {
            return Triple(quotedParts[0], quotedParts[1], quotedParts[2])
        }

        if (!triple.startsWith("[") || !triple.endsWith("]")) {
            return null
        }

        val rawParts =
            triple
                .removePrefix("[")
                .removeSuffix("]")
                .split(",")
                .map { it.trim().trim('"', '\'', ' ') }
                .filter { it.isNotBlank() }

        return if (rawParts.size == 3) {
            Triple(rawParts[0], rawParts[1], rawParts[2])
        } else {
            null
        }
    }

    private fun resolveGraphPathWithDemoFallback(datasetName: String): Path? =
        resolvePath("${config.output.graphsDir}/${datasetName}_new.json").takeIf { it.exists() }
            ?: resolvePath("${config.output.graphsDir}/demo_new.json").takeIf { it.exists() }

    private fun resolveSchemaPath(datasetName: String): Path {
        val datasetSchema = resolvePath("schemas/$datasetName.json")
        if (datasetName != "demo" && datasetSchema.exists()) {
            return datasetSchema
        }

        return resolvePath("schemas/demo.json")
    }

    private fun resolvePath(path: String): Path {
        val candidate = Path.of(path)
        return if (candidate.isAbsolute) candidate else rootDir.resolve(candidate)
    }

    private fun parseSubQuestions(raw: Any?): List<Map<String, String>> {
        if (raw !is List<*>) {
            return emptyList()
        }

        return raw.mapNotNull { item ->
            if (item !is Map<*, *>) {
                return@mapNotNull null
            }

            mapOf("sub-question" to (item["sub-question"]?.toString().orEmpty()))
        }
    }

    private fun parseInvolvedTypes(raw: Any?): Map<String, List<String>> {
        if (raw !is Map<*, *>) {
            return emptyMap()
        }

        return raw.entries.associate { (key, value) ->
            key.toString() to parseStringList(value)
        }
    }

    private fun parseStringList(raw: Any?): List<String> {
        if (raw !is List<*>) {
            return emptyList()
        }

        return raw.mapNotNull { it?.toString() }
    }

    companion object {
        private const val BACKEND_TRIPLE_LIMIT = 20
        private const val BACKEND_CHUNK_LIMIT = 10
        private const val NO_RELEVANT_TRIPLES = "No relevant information found"
        private const val NO_RELEVANT_CHUNKS = "No relevant chunks found"
        private const val FINAL_ANSWER_MARKER = "So the answer is:"
        private const val NEW_QUERY_MARKER = "The new query is:"
    }
}

internal fun <T> rerankCliEvidence(
    evidence: List<T>,
    question: String,
    topLimit: Int,
    rerankAbove: Int = topLimit,
    text: (T) -> String,
): List<T> {
    if (evidence.size <= rerankAbove) return evidence
    val keywords =
        question
            .lowercase(Locale.ROOT)
            .split(Regex("(?U)\\s+"))
            .filter { it.isNotEmpty() }
            .toSet()
    return evidence
        .map { item ->
            val content = text(item).lowercase(Locale.ROOT)
            item to keywords.count { it in content }
        }.sortedByDescending { it.second }
        .take(topLimit)
        .map { it.first }
}

internal fun readChunkEvidence(
    ids: List<String>,
    raw: Any?,
): Map<String, String> =
    buildMap {
        ids.forEachIndexed { index, id ->
            val content =
                when (raw) {
                    is List<*> -> raw.getOrNull(index)
                    is Map<*, *> -> raw[id]
                    else -> null
                }
            if (content != null) put(id, content.toString())
        }
    }

internal fun mergeChunkEvidence(
    target: MutableMap<String, String>,
    ids: List<String>,
    contents: Map<String, String>,
) {
    ids.forEach { id ->
        val content = contents[id]
        if (content == null) target.putIfAbsent(id, missingChunkContent(id)) else target[id] = content
    }
}

private fun missingChunkContent(id: String): String = "[Missing content for chunk $id]"

private fun String.takeCodePoints(limit: Int): String = substring(0, offsetByCodePoints(0, minOf(limit, codePointCount(0, length))))
