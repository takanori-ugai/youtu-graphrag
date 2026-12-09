package com.youtu.graphrag.shared.treecomm

import com.fasterxml.jackson.module.kotlin.jacksonObjectMapper
import com.youtu.graphrag.shared.graph.GraphNode
import com.youtu.graphrag.shared.graph.GraphRelationship
import com.youtu.graphrag.shared.retriever.TextEmbedder
import kotlin.test.Test
import kotlin.test.assertEquals

class TreeCommFixtureParityTest {
    @Test
    fun `matches shared embedding inputs and community partitions`() {
        val fixture =
            requireNotNull(javaClass.getResourceAsStream("/parity/treecomm.json")).use {
                jacksonObjectMapper().readTree(it)
            }
        val nodes =
            fixture["nodes"].properties().associate { (id, node) ->
                id to GraphNode(node[0].asText(), mapOf("name" to node[1].asText()))
            }
        val edges =
            fixture["edges"].map { edge ->
                GraphRelationship(nodes.getValue(edge[0].asText()), edge[1].asText(), nodes.getValue(edge[2].asText()))
            }
        val vectors =
            fixture["vectors"].properties().associate { (text, vector) ->
                text to vector.map { it.floatValue() }.toFloatArray()
            }
        val inputs = mutableListOf<String>()
        val embedder =
            object : TextEmbedder {
                override val dimensions = 2
                override val modelTag = "fixture"

                override fun embed(text: String): FloatArray {
                    inputs.add(text)
                    return vectors.getValue(text)
                }
            }

        fixture["cases"].forEach { case ->
            inputs.clear()
            val options = TreeCommOptions(mergeThreshold = case["threshold"].asDouble(), maxTotalCommunities = case["limit"].asInt())
            val communities = FastTreeComm(embedder = embedder).findCommunities(edges, options, identifyByInstance = true)
            val actual = communities.map { community -> community.members.map { it.properties["name"].toString() }.sorted() }
            assertEquals(case["partition"].map { group -> group.map { it.asText() } }, actual.sortedBy { it.joinToString() })
            assertEquals(vectors.keys.sorted(), inputs.sorted())
        }
    }
}
