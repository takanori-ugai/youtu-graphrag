package com.youtu.graphrag.shared.graph

import com.fasterxml.jackson.module.kotlin.jacksonObjectMapper
import java.nio.file.Files
import kotlin.test.Test
import kotlin.test.assertEquals

class GraphArtifactCodecTest {
    @Test
    fun `restores legacy GraphML and preserves Unicode properties and parallel edges on save`() {
        val directory = Files.createTempDirectory("graphrag-graphml")
        val legacy = directory.resolve("legacy.graphml")
        Files.writeString(
            legacy,
            """
            <graphml xmlns="http://graphml.graphdrawing.org/xmlns">
              <key id="d0" for="node" attr.name="d0" attr.type="string"/>
              <key id="d1" for="node" attr.name="d1" attr.type="string"/>
              <key id="d3" for="edge" attr.name="d3" attr.type="string"/>
              <graph edgedefault="directed">
                <node id="n0"><data key="d0">entity</data><data key="d1">{"name":"東京 &amp; 江戸","chunk id":"c1"}</data></node>
                <node id="n1"><data key="d0">entity</data><data key="d1">{"name":"日本"}</data></node>
                <edge id="e0" source="n0" target="n1"><data key="d3">"located_in"</data></edge>
                <edge id="e1" source="n0" target="n1"><data key="d3">related_to</data></edge>
              </graph>
            </graphml>
            """.trimIndent(),
        )
        val mapper = jacksonObjectMapper()
        val relationships = GraphArtifactCodec.read(legacy, mapper)
        assertEquals(listOf("located_in", "related_to"), relationships.map { it.relation })
        assertEquals("東京 & 江戸", relationships.first().startNode.properties["name"])
        assertEquals("c1", relationships.first().startNode.properties["chunk id"])

        val restored = directory.resolve("saved.graphml")
        GraphArtifactCodec.write(restored, restored, relationships, mapper)
        assertEquals(relationships, GraphArtifactCodec.read(restored, mapper))
        val fixture = requireNotNull(javaClass.getResource("/parity/kotlin.graphml")).readText().trim()
        assertEquals(fixture.substringAfter("?>"), Files.readString(restored).substringAfter("?>"))
    }
}
