package com.youtu.graphrag.shared.retriever

import com.youtu.graphrag.shared.graph.GraphNode
import com.youtu.graphrag.shared.graph.GraphRelationship
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class PythonGraphSearchTest {
    private val alice = node("Alice", "person", "a", description = "engineer")
    private val acme = node("Acme", "company", "a")
    private val paris = node("Paris", "city", "p")
    private val france = node("France", "country", "p")
    private val graph = listOf(GraphRelationship(alice, "works_at", acme), GraphRelationship(paris, "located", france))
    private val chunks = linkedMapOf("a" to "Alice works at Acme.", "p" to "Paris is in France.", "z" to "Other evidence.")
    private val scores =
        object : TextEmbedder {
            override val dimensions = 2
            override val modelTag = "fixed"

            override fun embed(text: String): FloatArray =
                when (text) {
                    "Question", "Paris,none,located,France,none", "Other evidence." -> floatArrayOf(1f, 0f)
                    "Alice engineer works_at Acme", "Alice represented_by Alice engineer" -> floatArrayOf(0.8f, 0.6f)
                    else -> floatArrayOf(0f, 1f)
                }
        }

    @Test
    fun `schema filtering constrains only the node path`() {
        val singlePath = search(paths = 1).search("Question", emptySet(), listOf("person"))
        assertEquals(
            listOf("(Alice engineer [schema_type: person], works_at, Acme [schema_type: company]) [score: 0.800]"),
            singlePath["triples"],
        )
        assertEquals(listOf("a"), singlePath["chunk_ids"])
        assertEquals(emptyList<String>(), singlePath["chunk_retrieval_results"])

        val dualPath = search(paths = 2).search("Question", emptySet(), listOf("person"))
        val triples = dualPath["triples"] as List<*>
        assertTrue(triples.first().toString().contains("located"))
        assertEquals((singlePath["triples"] as List<*>).single(), triples.last())
        assertEquals(listOf("p", "a"), dualPath["chunk_ids"])
        assertEquals(listOf(chunks["p"], chunks["a"]), dualPath["chunk_contents"])
    }

    @Test
    fun `semantic chunk hits preserve Python preview and evidence order`() {
        val result = search(paths = 1, limit = 1).search("Question", emptySet(), emptyList())
        assertEquals(listOf("z"), result["chunk_ids"])
        assertEquals(listOf("Other evidence."), result["chunk_contents"])
        assertEquals(listOf("[Chunk z] Other evidence.... [score: 1.000]"), result["chunk_retrieval_results"])
    }

    @Test
    fun `same names with different labels keep their own provenance`() {
        val keyword = node("Alice", "keyword-type", "z", label = "keyword")
        val search =
            PythonGraphSearch(
                listOf(GraphRelationship(alice, "works_at", acme), GraphRelationship(keyword, "represented_by", alice)),
                chunks,
                topK = 1,
                recallPaths = 1,
                embedder = scores,
                loadVectors = { texts -> texts.associateWith(scores::embed) },
            )
        val result = search.search("Question", emptySet(), listOf("keyword-type"))
        assertEquals(listOf("z", "a"), result["chunk_ids"])
        assertEquals(listOf(chunks["z"], chunks["a"]), result["chunk_contents"])
        assertEquals(emptyList<String>(), result["triples"])
    }

    @Test
    fun `keyword path yields a directed two hop edge from a node seed`() {
        val start = node("Start", null, "")
        val junction = node("Junction", null, "")
        val endpoint = node("Endpoint", null, "")
        val edges = listOf(GraphRelationship(start, "route", junction), GraphRelationship(junction, "path", endpoint))
        val embedder =
            object : TextEmbedder {
                override val dimensions = 2
                override val modelTag = "fixed-path"

                override fun embed(text: String): FloatArray =
                    when (text) {
                        "Question", "Start", "Start,none", "Junction path Endpoint" -> floatArrayOf(1f, 0f)
                        "Start route Junction" -> floatArrayOf(0.6f, 0.8f)
                        else -> floatArrayOf(0f, 1f)
                    }
            }
        val search = PythonGraphSearch(edges, emptyMap(), 1, 1, embedder) { texts -> texts.associateWith(embedder::embed) }

        val direct = search.search("Question", emptySet(), emptyList())
        val expanded = search.search("Question", setOf("endpoint"), emptyList())

        assertTrue((direct["triples"] as List<*>).single().toString().contains("route"))
        assertTrue((expanded["triples"] as List<*>).single().toString().contains("path"))
    }

    @Test
    fun `chunk reranking uses inner product and nonnegative cosine before applying the output limit`() {
        val embeddings =
            mapOf(
                "Question" to floatArrayOf(1f, 0f),
                "Broad" to floatArrayOf(1.2f, 2.4f),
                "Focused" to floatArrayOf(1f, 0f),
                "Opposite" to floatArrayOf(-0.5f, 0f),
            )
        val embedder =
            object : TextEmbedder {
                override val dimensions = 2
                override val modelTag = "fixed-rerank"

                override fun embed(text: String): FloatArray = embeddings.getValue(text)
            }
        val chunks = linkedMapOf("b" to "Broad", "f" to "Focused", "o" to "Opposite")
        val search = PythonGraphSearch(emptyList(), chunks, 3, 1, embedder) { texts -> texts.associateWith(embedder::embed) }

        val first = search.search("Question", emptySet(), emptyList(), outputLimit = 1)
        assertEquals(listOf("f"), first["chunk_ids"])

        val all = search.search("Question", emptySet(), emptyList())
        assertEquals(
            listOf(
                "[Chunk f] Focused... [score: 1.000]",
                "[Chunk b] Broad... [score: 0.824]",
                "[Chunk o] Opposite... [score: -0.250]",
            ),
            all["chunk_retrieval_results"],
        )
    }

    @Test
    fun `relation bonus changes reranking and unavailable triple vectors are skipped`() {
        val edges = graph + listOf(GraphRelationship(alice, "has", france), GraphRelationship(alice, "knows", paris))
        val embedder =
            object : TextEmbedder by scores {
                override fun embed(text: String): FloatArray =
                    if (text == "Alice engineer has France") {
                        floatArrayOf(0.75f, kotlin.math.sqrt(1f - 0.75f * 0.75f))
                    } else {
                        scores.embed(text)
                    }
            }
        val search =
            PythonGraphSearch(edges, chunks, 3, 1, embedder) { texts ->
                texts.filterNot { it == "Alice engineer knows Paris" }.associateWith(embedder::embed)
            }

        val result = search.search("Question", emptySet(), listOf("person"), outputLimit = 2)
        val triples = (result["triples"] as List<*>).map { it.toString() }
        assertEquals(2, triples.size)
        assertTrue(triples.first().contains(", has,") && triples.first().endsWith("[score: 0.850]"))
        assertTrue(triples.last().contains(", works_at,"))
    }

    private fun search(
        paths: Int,
        limit: Int = 2,
    ): PythonGraphSearch = PythonGraphSearch(graph, chunks, limit, paths, scores) { texts -> texts.associateWith(scores::embed) }

    private fun node(
        name: String,
        type: String?,
        chunkId: String,
        description: String = "",
        label: String = "entity",
    ): GraphNode =
        GraphNode(
            label,
            buildMap {
                put("name", name)
                put("chunk id", chunkId)
                if (type != null) put("schema_type", type)
                if (description.isNotEmpty()) put("description", description)
            },
        )
}
