package com.youtu.graphrag.shared.treecomm

import com.youtu.graphrag.shared.graph.GraphNode
import com.youtu.graphrag.shared.graph.GraphRelationship
import com.youtu.graphrag.shared.llm.LlmClient
import com.youtu.graphrag.shared.retriever.TextEmbedder
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class FastTreeCommTest {
    @Test
    fun `detectCommunities builds deterministic community metadata`() {
        val nodeA = GraphNode("entity", mapOf("name" to "A"))
        val nodeB = GraphNode("entity", mapOf("name" to "B"))
        val nodeC = GraphNode("entity", mapOf("name" to "C"))

        val relationships =
            listOf(
                GraphRelationship(nodeA, "links_to", nodeB),
                GraphRelationship(nodeB, "links_to", nodeC),
                GraphRelationship(nodeA, "links_to", nodeC),
            )

        val communities = FastTreeComm().detectCommunities(relationships)

        assertEquals(1, communities.size)
        assertEquals("community_1", communities[0]["community_id"])
        assertEquals(3, communities.sumOf { it["node_count"] as Int })
        assertEquals(setOf("A", "B", "C"), communities.flatMap { it["nodes"] as List<*> }.toSet())
        assertEquals(3, communities.single()["edge_count"])
    }

    @Test
    fun `detectCommunities returns empty list for empty relationships`() {
        val communities = FastTreeComm().detectCommunities(emptyList())
        assertEquals(0, communities.size)
    }

    @Test
    fun `detectCommunities preserves every entity under the community cap`() {
        val nodeA = GraphNode("entity", mapOf("name" to "Alpha"))
        val nodeB = GraphNode("entity", mapOf("name" to "Beta"))
        val nodeC = GraphNode("entity", mapOf("name" to "Gamma"))
        val nodeD = GraphNode("entity", mapOf("name" to "Delta"))

        val relationships =
            listOf(
                GraphRelationship(nodeA, "links_to", nodeB),
                GraphRelationship(nodeB, "links_to", nodeC),
                GraphRelationship(nodeC, "links_to", nodeD),
            )

        val communities =
            FastTreeComm().detectCommunities(
                relationships = relationships,
                options =
                    TreeCommOptions(
                        maxTotalCommunities = 1,
                        mergeThreshold = 0.0,
                        maxIterations = 10,
                    ),
            )

        assertEquals(1, communities.size)
        assertEquals(4, communities.first()["node_count"])
    }

    @Test
    fun `detectCommunities generates summary with deterministic fallback when llm unavailable`() {
        val nodeA = GraphNode("entity", mapOf("name" to "Alice"))
        val nodeB = GraphNode("entity", mapOf("name" to "Acme"))
        val relationships =
            listOf(
                GraphRelationship(nodeA, "works_at", nodeB),
            )

        val llmClient =
            object : LlmClient {
                override fun complete(prompt: String): String = ""
            }

        val communities =
            FastTreeComm(llmClient).detectCommunities(
                relationships = relationships,
                options =
                    TreeCommOptions(
                        enableSummary = true,
                        summaryMaxWords = 16,
                    ),
            )

        val summary = communities.first()["summary"]?.toString().orEmpty()
        assertTrue(summary.isNotBlank())
        assertTrue(summary.split(Regex("\\s+")).size <= 16)
    }

    @Test
    fun `treeComm options reject invalid ranges`() {
        assertFailsWith<IllegalArgumentException> { TreeCommOptions(structWeight = -0.1) }
        assertFailsWith<IllegalArgumentException> { TreeCommOptions(mergeThreshold = 1.1) }
        assertFailsWith<IllegalArgumentException> { TreeCommOptions(maxTotalCommunities = 0) }
        assertFailsWith<IllegalArgumentException> { TreeCommOptions(maxIterations = -1) }
        assertFailsWith<IllegalArgumentException> { TreeCommOptions(summaryMaxWords = 0) }
    }

    @Test
    fun `directed triples include attributes and retain entities with only attributes`() {
        val alice = GraphNode("entity", mapOf("name" to "Alice"))
        val bob = GraphNode("entity", mapOf("name" to "Bob"))
        val carol = GraphNode("entity", mapOf("name" to "Carol"))
        val attribute = GraphNode("attribute", mapOf("name" to "Carol"))
        val texts = mutableListOf<String>()
        val embedder =
            object : TextEmbedder {
                override val dimensions = 1
                override val modelTag = "fixture"

                override fun embed(text: String): FloatArray {
                    texts += text
                    return floatArrayOf(texts.size.toFloat())
                }
            }
        val communities =
            FastTreeComm(embedder = embedder).detectCommunities(
                listOf(
                    GraphRelationship(alice, "knows", bob),
                    GraphRelationship(alice, "colleague_of", bob),
                    GraphRelationship(carol, "has_attribute", attribute),
                ),
            )

        assertEquals(listOf("Alice knows Bob", "Bob", "Carol has_attribute Carol"), texts)
        assertEquals(setOf("Alice", "Bob", "Carol"), communities.flatMap { it["nodes"] as List<*> }.toSet())
        assertEquals(3, communities.sumOf { it["node_count"] as Int })
    }
}
