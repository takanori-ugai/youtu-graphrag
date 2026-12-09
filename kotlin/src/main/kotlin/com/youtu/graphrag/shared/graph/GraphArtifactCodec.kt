package com.youtu.graphrag.shared.graph

import com.fasterxml.jackson.core.type.TypeReference
import com.fasterxml.jackson.databind.ObjectMapper
import org.w3c.dom.Element
import java.nio.file.Files
import java.nio.file.Path
import java.util.IdentityHashMap
import javax.xml.XMLConstants
import javax.xml.parsers.DocumentBuilderFactory
import javax.xml.stream.XMLOutputFactory
import javax.xml.stream.XMLStreamWriter

internal object GraphArtifactCodec {
    private const val GRAPHML_NAMESPACE = "http://graphml.graphdrawing.org/xmlns"
    private val propertiesType = object : TypeReference<Map<String, Any?>>() {}
    private val relationshipsType = object : TypeReference<List<GraphRelationship>>() {}

    fun read(
        path: Path,
        mapper: ObjectMapper,
    ): List<GraphRelationship> =
        if (path.fileName.toString().endsWith(".graphml", ignoreCase = true)) {
            readGraphMl(path, mapper)
        } else {
            mapper.readValue(path.toFile(), relationshipsType)
        }

    fun write(
        path: Path,
        outputPath: Path,
        relationships: List<GraphRelationship>,
        mapper: ObjectMapper,
    ) {
        if (outputPath.fileName.toString().endsWith(".graphml", ignoreCase = true)) {
            writeGraphMl(path, relationships, mapper)
        } else {
            mapper.writerWithDefaultPrettyPrinter().writeValue(path.toFile(), relationships)
        }
    }

    private fun readGraphMl(
        path: Path,
        mapper: ObjectMapper,
    ): List<GraphRelationship> {
        val factory =
            DocumentBuilderFactory.newInstance().apply {
                isNamespaceAware = true
                setFeature("http://apache.org/xml/features/disallow-doctype-decl", true)
                setAttribute(XMLConstants.ACCESS_EXTERNAL_DTD, "")
                setAttribute(XMLConstants.ACCESS_EXTERNAL_SCHEMA, "")
            }
        val root = Files.newInputStream(path).use { factory.newDocumentBuilder().parse(it).documentElement }
        require(root.localName == "graphml") { "Invalid GraphML document" }
        val keys = root.children("key").associate { it.getAttribute("id") to it.getAttribute("attr.name") }
        val graph = root.children("graph").single()

        fun fields(element: Element): Map<String, String> =
            element.children("data").associate { datum ->
                val key = datum.getAttribute("key")
                (keys[key]?.takeIf { it.isNotBlank() } ?: key) to datum.textContent
            }
        val nodes =
            graph.children("node").associate { element ->
                val id = element.getAttribute("id")
                val data = fields(element)
                val rawProperties = data["properties"] ?: data["d1"]
                val properties =
                    if (rawProperties != null) {
                        runCatching { mapper.readValue(rawProperties, propertiesType) }.getOrNull()
                            ?: mapOf("name" to rawProperties)
                    } else {
                        mapOf("name" to (data["name"] ?: id))
                    }
                id to GraphNode(data["label"] ?: data["d0"] ?: "entity", properties)
            }
        return graph.children("edge").map { element ->
            val data = fields(element)
            GraphRelationship(
                startNode = nodes.getValue(element.getAttribute("source")),
                relation = data["relation"] ?: data["d3"]?.trim('"') ?: "related_to",
                endNode = nodes.getValue(element.getAttribute("target")),
            )
        }
    }

    private fun writeGraphMl(
        path: Path,
        relationships: List<GraphRelationship>,
        mapper: ObjectMapper,
    ) {
        val ids = IdentityHashMap<GraphNode, String>()
        val nodes = mutableListOf<GraphNode>()
        for (edge in relationships) {
            for (node in listOf(edge.startNode, edge.endNode)) {
                ids.getOrPut(node) {
                    nodes.add(node)
                    "n${nodes.lastIndex}"
                }
            }
        }
        Files.newOutputStream(path).use { stream ->
            val xml = XMLOutputFactory.newInstance().createXMLStreamWriter(stream, "UTF-8")
            try {
                xml.writeStartDocument("UTF-8", "1.0")
                xml.writeStartElement("graphml")
                xml.writeDefaultNamespace(GRAPHML_NAMESPACE)
                xml.key("d0", "node", "label", "string")
                xml.key("d1", "node", "d1", "string")
                xml.key("d2", "node", "level", "long")
                xml.key("d3", "edge", "relation", "string")
                xml.writeStartElement("graph")
                xml.writeAttribute("edgedefault", "directed")
                for (node in nodes) {
                    xml.writeStartElement("node")
                    xml.writeAttribute("id", ids.getValue(node))
                    xml.data("d0", node.label)
                    xml.data("d1", mapper.writeValueAsString(node.properties))
                    val level =
                        when (node.label) {
                            "attribute" -> "1"
                            "keyword" -> "3"
                            "community" -> "4"
                            else -> "2"
                        }
                    xml.data("d2", level)
                    xml.writeEndElement()
                }
                relationships.forEachIndexed { index, edge ->
                    xml.writeStartElement("edge")
                    xml.writeAttribute("id", "e$index")
                    xml.writeAttribute("source", ids.getValue(edge.startNode))
                    xml.writeAttribute("target", ids.getValue(edge.endNode))
                    xml.data("d3", edge.relation)
                    xml.writeEndElement()
                }
                xml.writeEndDocument()
            } finally {
                xml.close()
            }
        }
    }

    private fun Element.children(tag: String): List<Element> =
        (0 until childNodes.length).mapNotNull { childNodes.item(it) as? Element }.filter { it.localName == tag }

    private fun XMLStreamWriter.key(
        id: String,
        target: String,
        name: String,
        type: String,
    ) {
        writeEmptyElement("key")
        writeAttribute("id", id)
        writeAttribute("for", target)
        writeAttribute("attr.name", name)
        writeAttribute("attr.type", type)
    }

    private fun XMLStreamWriter.data(
        id: String,
        content: String,
    ) {
        writeStartElement("data")
        writeAttribute("key", id)
        require(
            content.codePoints().allMatch {
                it == 0x9 || it == 0xA || it == 0xD || it in 0x20..0xD7FF ||
                    it in 0xE000..0xFFFD || it in 0x10000..0x10FFFF
            },
        ) { "GraphML data contains a character forbidden by XML 1.0" }
        writeCharacters(content)
        writeEndElement()
    }
}
