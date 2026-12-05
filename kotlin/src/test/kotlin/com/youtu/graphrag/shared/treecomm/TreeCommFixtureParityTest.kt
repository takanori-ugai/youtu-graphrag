package com.youtu.graphrag.shared.treecomm

import com.youtu.graphrag.shared.graph.GraphNode
import com.youtu.graphrag.shared.graph.GraphRelationship
import com.youtu.graphrag.shared.retriever.TextEmbedder
import kotlin.test.Test
import kotlin.test.assertEquals

class TreeCommFixtureParityTest {
    private val nodes = ('A'..'H').map { GraphNode("entity", mapOf("name" to it.toString())) }
    private val edges =
        (0..3).map { index -> GraphRelationship(nodes[index], "links_to", nodes[index + 4]) }

    private val embedder =
        object : TextEmbedder {
            override val dimensions = 2
            override val modelTag = "fixture"

            override fun embed(text: String): FloatArray {
                val index = text.first() - 'A'
                val horizontal = if (index < 4) 1f else -1f
                val vertical = listOf(0f, 0.01f, 0.20f, 0.21f)[index % 4]
                return floatArrayOf(horizontal, vertical)
            }
        }

    @Test
    fun `embedding clusters can span disconnected graph components`() {
        val partitions = partition(TreeCommOptions(mergeThreshold = 0.5))

        assertEquals(setOf(setOf("A", "B", "C", "D"), setOf("E", "F", "G", "H")), partitions)
    }

    @Test
    fun `threshold and community budget control secondary splits`() {
        assertEquals(
            setOf(setOf("A", "B"), setOf("C", "D"), setOf("E", "F"), setOf("G", "H")),
            partition(TreeCommOptions(mergeThreshold = 1.0)),
        )
        assertEquals(
            setOf(setOf("A", "B", "C", "D"), setOf("E", "F", "G", "H")),
            partition(TreeCommOptions(mergeThreshold = 1.0, maxTotalCommunities = 2)),
        )
    }

    private fun partition(options: TreeCommOptions): Set<Set<*>> =
        FastTreeComm(embedder = embedder)
            .detectCommunities(edges, options)
            .map { (it["nodes"] as List<*>).toSet() }
            .toSet()
}
