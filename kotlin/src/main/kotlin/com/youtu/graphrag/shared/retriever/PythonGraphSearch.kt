package com.youtu.graphrag.shared.retriever

import com.youtu.graphrag.shared.graph.GraphNode
import com.youtu.graphrag.shared.graph.GraphRelationship
import java.util.IdentityHashMap
import java.util.Locale
import java.util.PriorityQueue
import kotlin.math.sqrt

internal class PythonGraphSearch(
    relationships: List<GraphRelationship>,
    private val chunks: Map<String, String>,
    private val topK: Int,
    private val recallPaths: Int,
    private val embedder: TextEmbedder,
    preserveNodeIdentity: Boolean = false,
    private val fallbackSearch: (() -> PythonGraphSearch)? = null,
    loadVectors: (List<String>) -> Map<String, FloatArray>,
) {
    private data class NodeKey(
        val label: String,
        val name: String,
    )

    private data class Node(
        val id: Int,
        val name: String,
        val label: String,
        val properties: Map<String, Any?>,
    ) {
        val text =
            "$name ${properties["description"].asDisplayText()}".trim().ifBlank { "[Node: ${label}_$id]" }
        val indexText = "${name.ifBlank { "none" }},${properties["description"].asDisplayText().ifBlank { "none" }}"
        val schemaType = properties["schema_type"].asDisplayText()
        val displayProperties =
            properties
                .filterKeys { it !in HIDDEN_PROPERTIES }
                .entries
                .joinToString(", ") { (key, value) -> "$key: ${value.asDisplayText()}" }
                .takeIf { it.isNotEmpty() }
                ?.let { "[$it]" }
                .orEmpty()
    }

    private data class Edge(
        val source: Int,
        val relation: String,
        val target: Int,
    )

    private data class Hit<T>(
        val item: T,
        val score: Double,
    )

    private val nodes = mutableListOf<Node>()
    private val edges: List<Edge>
    private val chunkReferences: Map<Edge, Set<String>>
    private val outgoing: Map<Int, List<Edge>>
    private val incident: Map<Int, List<Edge>>
    private val relations: List<String>
    private val keywordIndex: Map<String, List<Int>>
    private val vectors: Map<String, FloatArray>
    private val normalizedVectors: Map<String, FloatArray>

    init {
        val ids = mutableMapOf<NodeKey, Int>()
        val identities = IdentityHashMap<GraphNode, Int>()

        fun register(node: GraphNode): Int {
            val name = node.properties["name"].asDisplayText()

            fun addNode(): Int {
                nodes.add(Node(nodes.size, name, node.label, node.properties))
                return nodes.lastIndex
            }
            return if (preserveNodeIdentity) {
                identities.getOrPut(node, ::addNode)
            } else {
                ids.getOrPut(NodeKey(node.label, name), ::addNode)
            }
        }
        val references = linkedMapOf<Edge, MutableSet<String>>()
        relationships.forEach { relationship ->
            val edge = Edge(register(relationship.startNode), relationship.relation, register(relationship.endNode))
            val idsForEdge = references.getOrPut(edge) { linkedSetOf() }
            listOf(relationship.startNode, relationship.endNode).forEach { node ->
                val id = node.properties["chunk id"].asDisplayText()
                if (id in chunks) idsForEdge.add(id)
            }
        }
        chunkReferences = references
        val bySource = references.keys.groupBy { it.source }
        outgoing = bySource.mapValues { (_, group) -> group.groupBy { it.target }.values.flatten() }
        edges = nodes.indices.flatMap { outgoing[it].orEmpty() }
        val byTarget = edges.groupBy { it.target }
        incident = nodes.indices.associateWith { (outgoing[it].orEmpty() + byTarget[it].orEmpty()).distinct() }
        relations = edges.map { it.relation }.distinct().sorted()
        keywordIndex =
            nodes
                .withIndex()
                .flatMap { (id, node) ->
                    node.text
                        .lowercase(Locale.ROOT)
                        .split(WHITESPACE)
                        .filter { it.length > 2 }
                        .distinct()
                        .map { it to id }
                }.groupBy({ it.first }, { it.second })
        val texts =
            (
                nodes.flatMap { listOf(it.text, it.indexText) } +
                    edges.flatMap { listOf(tripleText(it), tripleIndexText(it)) } +
                    relations + chunks.values
            ).distinct()
        vectors = loadVectors(texts)
        normalizedVectors = vectors.mapValues { (_, vector) -> vector.normalized() }
    }

    fun search(
        question: String,
        keywords: Set<String>,
        nodeTypes: List<String>,
        outputLimit: Int = topK,
    ): Map<String, Any> {
        require(outputLimit >= 0) { "outputLimit must be non-negative" }
        if (topK == 0 || outputLimit == 0 || (nodes.isEmpty() && chunks.isEmpty())) return result(emptyList(), emptyList())
        val query =
            try {
                embedder.embed(question)
            } catch (error: RemoteEmbeddingUnavailable) {
                return (fallbackSearch ?: throw error)().search(question, keywords, nodeTypes, outputLimit)
            }
        val normalizedQuery = query.normalized()
        val filteredNodes =
            if (nodeTypes.isEmpty()) {
                emptyList()
            } else {
                nodes.indices.filter { id ->
                    val node = nodes[id]
                    node.schemaType in nodeTypes || (node.schemaType.isEmpty() && node.label == "entity")
                }
            }

        val nodeCandidates =
            if (filteredNodes.isEmpty()) {
                retrieveNodeEdges(normalizedQuery, keywords)
            } else {
                val topNodes = rank(filteredNodes, topK) { id -> similarity(normalizedQuery, nodes[id].indexText) }
                val ids = topNodes.map { it.item }.ifEmpty { filteredNodes.take(topK) }.toSet()
                edges
                    .asSequence()
                    .filter { it.source in ids || it.target in ids }
                    .take(topK)
                    .toList()
            }
        val nodeHits = rerankNodeEdges(nodeCandidates, normalizedQuery, outputLimit)
        val tripleHits = if (recallPaths == 1) emptyList() else retrieveTripleEdges(normalizedQuery)
        val selected = (tripleHits + nodeHits).sortedByDescending { it.score }.distinctBy { it.item }.take(outputLimit)
        val chunkHits =
            if (filteredNodes.isEmpty()) {
                val candidates = rank(chunks.keys, topK) { id -> dot(query, vectors[chunks.getValue(id)]) }
                rerankChunkHits(candidates, normalizedQuery, outputLimit)
            } else {
                emptyList()
            }
        return result(selected, chunkHits)
    }

    private fun rerankNodeEdges(
        edges: List<Edge>,
        query: FloatArray,
        limit: Int,
    ): List<Hit<Edge>> =
        rank(edges, limit, minScore = 0.05, includeBoundary = false) { edge ->
            val bonus = if (edge.relation.lowercase(Locale.ROOT) in RELATION_BONUS) 0.1 else 0.0
            similarity(query, tripleText(edge)) + bonus
        }

    private fun rerankChunkHits(
        candidates: List<Hit<String>>,
        query: FloatArray,
        limit: Int,
    ): List<Hit<String>> =
        rank(candidates, limit) { hit ->
            val cosine = similarity(query, chunks.getValue(hit.item))
            if (cosine.isFinite()) (hit.score + cosine.coerceAtLeast(0.0)) / 2.0 else hit.score
        }.map { Hit(it.item.item, it.score) }

    private fun retrieveNodeEdges(
        query: FloatArray,
        keywords: Set<String>,
    ): List<Edge> {
        val seedCount = minOf(topK.toLong() * 3L, 50L).toInt()
        val candidates =
            rank(nodes.indices, seedCount) { id -> similarity(query, nodes[id].indexText) }
                .mapTo(linkedSetOf()) { it.item }
        val keywordCandidates = linkedSetOf<Int>()
        for (keyword in keywords) {
            keywordCandidates.addAll(keywordIndex[keyword].orEmpty().take(50))
            if (keywordCandidates.size > 200) break
        }
        candidates.addAll(keywordCandidates)
        val seeds =
            rank(candidates, topK, minScore = 0.05, includeBoundary = false) { id -> similarity(query, nodes[id].text) }
                .map { it.item }
        val topRelations = rank(relations, topK) { similarity(query, it) }.mapTo(mutableSetOf()) { it.item }
        val selected = linkedSetOf<Edge>()
        val neighbors = seeds.flatMap { id -> outgoing[id].orEmpty().map { it.target } }.toSet()
        seeds.forEach { id ->
            val firstEdges = incident[id].orEmpty().distinctBy { it.source to it.target }
            selected.addAll(firstEdges.filter { (if (it.source == id) it.target else it.source) in neighbors })
            selected.addAll(incident[id].orEmpty().filter { it.relation in topRelations })
        }
        selected.addAll(keywordPaths(seeds, keywords))
        return selected.toList()
    }

    private fun keywordPaths(
        seeds: List<Int>,
        keywords: Set<String>,
    ): Set<Edge> {
        if (keywords.isEmpty()) return emptySet()
        val found = linkedSetOf<Edge>()
        val visited = mutableSetOf<Int>()

        fun visit(
            node: Int,
            path: List<Edge>,
        ) {
            if (!visited.add(node)) return
            val text = nodes[node].text.lowercase(Locale.ROOT)
            if (keywords.any { it in text }) found.addAll(path)
            if (path.size < 2) {
                outgoing[node].orEmpty().distinctBy { it.target }.forEach { edge -> visit(edge.target, path + edge) }
            }
        }
        seeds.forEach { visit(it, emptyList()) }
        return found
    }

    private fun retrieveTripleEdges(query: FloatArray): List<Hit<Edge>> =
        rank(edges, minOf(topK, 50), minScore = 0.1) { similarity(query, tripleIndexText(it)) }

    private fun result(
        triples: List<Hit<Edge>>,
        chunkHits: List<Hit<String>>,
    ): Map<String, Any> {
        val ids = linkedSetOf<String>()
        chunkHits.forEach { ids.add(it.item) }
        triples.forEach { hit ->
            ids.addAll(chunkReferences.getValue(hit.item))
        }
        return mapOf(
            "triples" to
                triples.filterNot { it.item.relation in HIDDEN_RELATIONS }.map { hit ->
                    val (source, relation, target) = hit.item
                    "(${nodes[source].text} ${nodes[source].displayProperties}, $relation, " +
                        "${nodes[target].text} ${nodes[target].displayProperties}) [score: ${formatScore(hit.score)}]"
                },
            "chunk_ids" to ids.toList(),
            "chunk_contents" to ids.map(chunks::getValue),
            "chunk_retrieval_results" to
                chunkHits.map { hit ->
                    val text = chunks.getValue(hit.item)
                    val end = text.offsetByCodePoints(0, minOf(200, text.codePointCount(0, text.length)))
                    "[Chunk ${hit.item}] ${text.substring(0, end)}... [score: ${formatScore(hit.score)}]"
                },
        )
    }

    private fun tripleText(edge: Edge): String = "${nodes[edge.source].text} ${edge.relation} ${nodes[edge.target].text}"

    private fun tripleIndexText(edge: Edge): String = "${nodes[edge.source].indexText},${edge.relation},${nodes[edge.target].indexText}"

    private fun similarity(
        query: FloatArray,
        text: String,
    ): Double = dot(query, normalizedVectors[text])

    private fun <T> rank(
        items: Iterable<T>,
        limit: Int,
        minScore: Double = Double.NEGATIVE_INFINITY,
        includeBoundary: Boolean = true,
        score: (T) -> Double,
    ): List<Hit<T>> {
        if (limit <= 0) return emptyList()
        val worstFirst = compareBy<IndexedValue<Hit<T>>> { it.value.score }.thenByDescending { it.index }
        val best = PriorityQueue(worstFirst)
        items.forEachIndexed { index, item ->
            val value = score(item)
            if (value.isFinite() && (value > minScore || (includeBoundary && value == minScore))) {
                val hit = IndexedValue(index, Hit(item, value))
                if (best.size < limit) {
                    best.add(hit)
                } else if (worstFirst.compare(hit, best.peek()) > 0) {
                    best.poll()
                    best.add(hit)
                }
            }
        }
        return best.sortedWith(worstFirst.reversed()).map { it.value }
    }

    private companion object {
        val WHITESPACE = Regex("\\s+")
        val HIDDEN_PROPERTIES = setOf("name", "description", "properties", "label", "chunk id", "level")
        val HIDDEN_RELATIONS = setOf("represented_by", "kw_filter_by")
        val RELATION_BONUS = setOf("is", "was", "has", "had", "contains", "located", "born", "died")

        fun Any?.asDisplayText(): String =
            when (this) {
                null -> ""
                is List<*> -> joinToString(", ") { it.asDisplayText() }
                else -> toString()
            }

        fun FloatArray.normalized(): FloatArray {
            val norm = sqrt(sumOf { it.toDouble() * it })
            return if (norm == 0.0) this else FloatArray(size) { (this[it] / norm).toFloat() }
        }

        fun dot(
            left: FloatArray,
            right: FloatArray?,
        ): Double =
            if (right == null || left.size != right.size) {
                Double.NEGATIVE_INFINITY
            } else {
                left.indices.sumOf { left[it].toDouble() * right[it] }
            }

        fun formatScore(value: Double): String = String.format(Locale.US, "%.3f", value)
    }
}
