package com.youtu.graphrag.shared.treecomm

import com.fasterxml.jackson.databind.ObjectMapper
import com.youtu.graphrag.shared.graph.GraphNode
import com.youtu.graphrag.shared.graph.GraphRelationship
import com.youtu.graphrag.shared.llm.LlmClient
import com.youtu.graphrag.shared.llm.LlmOutputParser
import com.youtu.graphrag.shared.llm.NoopLlmClient
import com.youtu.graphrag.shared.retriever.MiniLmTextEmbedder
import com.youtu.graphrag.shared.retriever.TextEmbedder
import java.nio.FloatBuffer
import java.util.IdentityHashMap
import kotlin.math.max
import kotlin.math.sqrt

data class TreeCommOptions(
    val embeddingModel: String = "all-MiniLM-L6-v2",
    val structWeight: Double = 0.3,
    // Retained for callers using the Python-compatible configuration. Both values use K-means.
    val enableFastMode: Boolean = true,
    val maxTotalCommunities: Int = 100,
    val enableSummary: Boolean = true,
    val mergeThreshold: Double = 0.5,
    val maxIterations: Int = 1,
    val summaryMaxWords: Int = 99,
) {
    init {
        require(structWeight in 0.0..1.0) { "structWeight must be between 0.0 and 1.0" }
        require(mergeThreshold in 0.0..1.0) { "mergeThreshold must be between 0.0 and 1.0" }
        require(maxTotalCommunities >= 1) { "maxTotalCommunities must be at least 1" }
        require(maxIterations >= 0) { "maxIterations must be non-negative" }
        require(summaryMaxWords >= 1) { "summaryMaxWords must be at least 1" }
    }
}

internal data class GraphCommunity(
    val id: String,
    val name: String,
    val summary: String?,
    val members: List<GraphNode>,
    val keywords: List<GraphNode>,
    val edgeCount: Int,
) {
    fun asMap(): Map<String, Any> =
        buildMap {
            put("community_id", id)
            put("name", name)
            put("node_count", members.size)
            put("edge_count", edgeCount)
            put("nodes", members.map { it.properties.getValue("name") })
            put("keywords", keywords.map { it.properties.getValue("name") })
            summary?.let { put("summary", it) }
        }
}

class FastTreeComm(
    private val llmClient: LlmClient = NoopLlmClient(),
    private val embedder: TextEmbedder? = null,
) {
    fun detectCommunities(
        relationships: List<GraphRelationship>,
        options: TreeCommOptions = TreeCommOptions(),
    ): List<Map<String, Any>> = findCommunities(relationships, options).map(GraphCommunity::asMap)

    internal fun findCommunities(
        relationships: List<GraphRelationship>,
        options: TreeCommOptions,
        identifyByInstance: Boolean = false,
    ): List<GraphCommunity> {
        val nodeIds = IdentityHashMap<GraphNode, Int>()
        val graphNodes = linkedMapOf<NodeKey, GraphNode>()

        fun key(node: GraphNode): NodeKey {
            val id = if (identifyByInstance) nodeIds.getOrPut(node) { nodeIds.size } else 0
            val key =
                NodeKey(
                    node.label,
                    node.properties["name"]
                        ?.toString()
                        ?.trim()
                        .orEmpty(),
                    id,
                )
            graphNodes.putIfAbsent(key, node)
            return key
        }

        val outgoing = linkedMapOf<NodeKey, MutableMap<NodeKey, String>>()
        val degrees = mutableMapOf<NodeKey, Int>()
        val edges =
            relationships.mapNotNull { relationship ->
                val source = key(relationship.startNode)
                val target = key(relationship.endNode)
                if (source.name.isBlank() || target.name.isBlank()) return@mapNotNull null
                outgoing.getOrPut(source) { linkedMapOf() }.putIfAbsent(target, relationship.relation)
                outgoing.getOrPut(target) { linkedMapOf() }
                degrees.merge(source, 1, Int::plus)
                degrees.merge(target, 1, Int::plus)
                source to target
            }
        val entities = outgoing.keys.filter { it.label == "entity" }
        if (entities.isEmpty()) return emptyList()

        val embeddings =
            if (entities.size <= 2) {
                emptyMap()
            } else {
                val texts =
                    entities.map { node ->
                        outgoing
                            .getValue(node)
                            .entries
                            .map { (neighbor, relation) ->
                                "${node.name} $relation ${neighbor.name}"
                            }.distinct()
                            .joinToString(" ")
                            .ifBlank { node.name }
                    }
                val model = embedder ?: MiniLmTextEmbedder
                require(embedder != null || options.embeddingModel in MINILM_MODEL_NAMES) {
                    "Configure an embedding provider to use TreeComm model '${options.embeddingModel}'"
                }
                val vectors = texts.chunked(128).flatMap(model::embedAll)
                entities.zip(vectors).toMap()
            }
        val initialClusters = split(entities, embeddings, options.maxTotalCommunities).sortedByDescending { it.size }
        val communities = mutableListOf<List<NodeKey>>()
        initialClusters.forEachIndexed { index, cluster ->
            // Reserve one slot for each initial cluster still to be processed.
            val slots = options.maxTotalCommunities - communities.size - (initialClusters.lastIndex - index)
            val refined =
                if (cluster.size > 3 && slots > 1) {
                    refine(cluster, embeddings, outgoing, degrees, options)
                } else {
                    listOf(cluster)
                }
            communities += if (refined.size <= slots) refined else listOf(cluster)
        }
        val sortedCommunities = communities.sortedWith(compareByDescending<List<NodeKey>> { it.size }.thenBy { it.first().name })

        val details =
            sortedCommunities.mapIndexed { index, community ->
                val keywords = representativeMembers(community, embeddings, degrees, options.structWeight)
                val memberSet = community.toSet()
                val edgeCount = edges.count { (source, target) -> source in memberSet && target in memberSet }
                CommunityDetails(index, community, keywords, edgeCount)
            }
        val descriptions = describeCommunities(details, options)

        return details.map { community ->
            val description = descriptions[community.id]
            val fallbackSummary =
                if (options.enableSummary && community.members.size >= 2) {
                    "Community of ${community.members.size} members"
                } else {
                    null
                }
            GraphCommunity(
                id = "community_${community.id + 1}",
                name = description?.name ?: "Community_${community.id}",
                summary = description?.summary ?: fallbackSummary,
                members = community.members.map(graphNodes::getValue),
                keywords = community.keywords.map(graphNodes::getValue),
                edgeCount = community.edgeCount,
            )
        }
    }

    private data class CommunityDetails(
        val id: Int,
        val members: List<NodeKey>,
        val keywords: List<NodeKey>,
        val edgeCount: Int,
    )

    private data class CommunityDescription(
        val name: String?,
        val summary: String?,
    )

    private data class NodeKey(
        val label: String,
        val name: String,
        val instanceId: Int,
    )

    private data class MergeCandidate(
        val left: Int,
        val right: Int,
        val similarity: Double,
    )

    private fun split(
        nodes: List<NodeKey>,
        embeddings: Map<NodeKey, FloatArray>,
        limit: Int = 200,
    ): List<List<NodeKey>> {
        if (nodes.size <= 2 || limit == 1) return listOf(nodes)

        val points = nodes.map(embeddings::getValue)
        val distinctPoints = points.map(FloatBuffer::wrap).toSet().size
        val clusterCount = minOf(max(2, nodes.size / 10), nodes.size / 2, 200, limit, distinctPoints)
        if (clusterCount <= 1) return listOf(nodes)

        val data =
            Array(points.size) { index ->
                val point = points[index]
                DoubleArray(point.size) { dimension -> point[dimension].toDouble() }
            }
        val labels = deterministicKMeans(data, clusterCount)
        return nodes
            .withIndex()
            .groupBy({ labels[it.index] }, { it.value })
            .values
            .toList()
    }

    private fun refine(
        nodes: List<NodeKey>,
        embeddings: Map<NodeKey, FloatArray>,
        outgoing: Map<NodeKey, Map<NodeKey, String>>,
        degrees: Map<NodeKey, Int>,
        options: TreeCommOptions,
    ): List<List<NodeKey>> {
        var clusters = split(nodes, embeddings)
        val threshold = max(0.5, options.mergeThreshold)
        repeat(options.maxIterations) {
            if (clusters.size <= 1) return clusters
            val centers = clusters.map { representativeMembers(it, embeddings, degrees, options.structWeight).first() }
            val centerSet = centers.toSet()
            val neighbors = centers.map { center -> outgoing.getValue(center).keys.filterTo(mutableSetOf()) { it in centerSet } }
            val candidates = mutableListOf<MergeCandidate>()

            for (left in clusters.indices) {
                for (right in left + 1 until clusters.size) {
                    if (clusters[left].size + clusters[right].size > 100) continue

                    val intersection = neighbors[left].count { it in neighbors[right] }
                    val union = neighbors[left].size + neighbors[right].size - intersection
                    val structural = intersection / (union + 1e-9)
                    val semantic = cosine(embeddings.getValue(centers[left]), embeddings.getValue(centers[right]))
                    val similarity = options.structWeight * structural + (1 - options.structWeight) * semantic
                    if (similarity >= threshold) {
                        candidates.add(MergeCandidate(left, right, similarity))
                    }
                }
            }

            if (candidates.isEmpty()) return clusters
            val merged = mutableSetOf<Int>()
            val next = mutableListOf<List<NodeKey>>()
            candidates.sortedByDescending { it.similarity }.forEach { candidate ->
                if (candidate.left !in merged && candidate.right !in merged) {
                    next.add(clusters[candidate.left] + clusters[candidate.right])
                    merged.add(candidate.left)
                    merged.add(candidate.right)
                }
            }
            next.addAll(clusters.filterIndexed { index, _ -> index !in merged })
            clusters = next
        }
        return clusters
    }

    private fun representativeMembers(
        members: List<NodeKey>,
        embeddings: Map<NodeKey, FloatArray>,
        degrees: Map<NodeKey, Int>,
        structuralWeight: Double,
    ): List<NodeKey> {
        if (members.size <= MAX_KEYWORDS) return members

        val total = FloatArray(embeddings.getValue(members.first()).size)
        members.forEach { node ->
            val embedding = embeddings.getValue(node)
            total.indices.forEach { index -> total[index] += embedding[index] }
        }
        val maxDegree = members.maxOf { degrees.getValue(it) }
        return members
            .sortedByDescending { node ->
                val structural = degrees.getValue(node).toDouble() / maxDegree
                val semantic = cosine(embeddings.getValue(node), total)
                structuralWeight * structural + (1 - structuralWeight) * semantic
            }.take(MAX_KEYWORDS)
    }

    private fun cosine(
        left: FloatArray,
        right: FloatArray,
    ): Double {
        var dot = 0.0
        var leftNorm = 0.0
        var rightNorm = 0.0
        for (index in left.indices) {
            dot += left[index].toDouble() * right[index]
            leftNorm += left[index].toDouble() * left[index]
            rightNorm += right[index].toDouble() * right[index]
        }
        return dot / (sqrt(leftNorm) * sqrt(rightNorm) + 1e-9)
    }

    private fun describeCommunities(
        communities: List<CommunityDetails>,
        options: TreeCommOptions,
    ): Map<Int, CommunityDescription> {
        if (!options.enableSummary) return emptyMap()

        return buildMap {
            communities.filter { it.members.size >= 2 }.chunked(5).forEach { batch ->
                val data =
                    batch.map { community ->
                        mapOf(
                            "id" to community.id,
                            "center" to community.keywords.first().name,
                            "members" to community.members.take(10).map { it.name },
                            "size" to community.members.size,
                        )
                    }
                val prompt =
                    """
                    Generate names and summaries for the following ${data.size} communities.
                    Communities data: ${MAPPER.writeValueAsString(data)}

                    For each community, follow these guidelines:
                    1. Reflect geographic, cultural, or member traits in the name. Use hyphens if needed.
                    2. Highlight key attributes in at most ${options.summaryMaxWords} words, in the language of the center node.
                    3. Return a JSON array of objects with id, name, and summary.
                    """.trimIndent()
                val results =
                    runCatching { LlmOutputParser.parseJsonValue(llmClient.complete(prompt)) as? List<*> }
                        .getOrNull()
                        .orEmpty()
                val ids = batch.map { it.id }.toSet()
                results.filterIsInstance<Map<*, *>>().forEach { result ->
                    val id = result["id"]?.toString()?.toIntOrNull()
                    if (id != null && id in ids) {
                        val name = (result["name"] as? String)?.trim()?.takeIf { it.isNotEmpty() }
                        val summary =
                            (result["summary"] as? String)
                                ?.trim()
                                ?.takeIf { it.isNotEmpty() }
                                ?.split(Regex("\\s+"))
                                ?.take(options.summaryMaxWords)
                                ?.joinToString(" ")
                        put(id, CommunityDescription(name, summary))
                    }
                }
            }
        }
    }

    companion object {
        private const val MAX_KEYWORDS = 5
        private val MAPPER = ObjectMapper()
        internal val MINILM_MODEL_NAMES = MiniLmTextEmbedder.modelNames
    }
}
