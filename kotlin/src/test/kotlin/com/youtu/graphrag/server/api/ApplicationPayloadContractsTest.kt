package com.youtu.graphrag.server.api

import io.ktor.server.engine.embeddedServer
import io.ktor.server.netty.Netty
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class ApplicationPayloadContractsTest {
    @Test
    fun `HTTP dataset operations accept omitted and default client IDs`() {
        val server = embeddedServer(Netty, host = "127.0.0.1", port = 0) { youtuGraphRagModule() }.start(wait = false)
        try {
            val port =
                runBlocking {
                    server.engine
                        .resolvedConnectors()
                        .single()
                        .port
                }
            val client = HttpClient.newHttpClient()
            val routes =
                listOf(
                    "/api/construct-graph" to """{"dataset_name":"invalid.name"}""",
                    "/api/ask-question" to """{"dataset_name":"invalid.name","question":"Question"}""",
                    "/api/datasets/invalid.name/reconstruct" to "{}",
                )
            for ((path, body) in routes) {
                for (query in listOf("", "?client_id=default")) {
                    val request =
                        HttpRequest
                            .newBuilder(URI.create("http://127.0.0.1:$port$path$query"))
                            .header("Content-Type", "application/json")
                            .POST(HttpRequest.BodyPublishers.ofString(body))
                            .build()
                    val response = client.send(request, HttpResponse.BodyHandlers.ofString())
                    assertEquals(400, response.statusCode())
                    val payload = Json.parseToJsonElement(response.body()).jsonObject
                    assertEquals("Invalid request", payload["detail"]?.jsonPrimitive?.content, path + query)
                }
            }
        } finally {
            server.stop(0, 0)
        }
    }

    @Test
    fun `progress payload keeps strict websocket contract fields`() {
        val payload =
            progressPayload(
                stage = "retrieval",
                progress = 65,
                message = "Initial retrieval...",
                timestamp = "2026-05-13T00:00:00",
            )

        assertEquals(setOf("type", "stage", "progress", "message", "timestamp"), payload.keys)
        assertEquals("progress", payload["type"])
        assertEquals("retrieval", payload["stage"])
        assertEquals(65, payload["progress"])
    }

    @Test
    fun `stage event payload keeps strict websocket contract fields`() {
        val payload =
            stageEventPayload(
                type = "complete",
                stage = "construction",
                message = "Graph construction completed!",
                timestamp = "2026-05-13T00:00:00",
            )

        assertEquals(setOf("type", "stage", "message", "timestamp"), payload.keys)
        assertEquals("complete", payload["type"])
        assertEquals("construction", payload["stage"])
    }

    @Test
    fun `qa update payload merges extra fields without dropping envelope`() {
        val payload =
            qaUpdatePayload(
                stage = "ircot",
                extra = mapOf("step" to 2, "max_steps" to 5),
                timestamp = "2026-05-13T00:00:00",
            )

        assertEquals("qa_update", payload["type"])
        assertEquals("ircot", payload["stage"])
        assertEquals(2, payload["step"])
        assertEquals(5, payload["max_steps"])
        assertTrue(payload.keys.containsAll(listOf("type", "stage", "timestamp", "step", "max_steps")))
    }
}
