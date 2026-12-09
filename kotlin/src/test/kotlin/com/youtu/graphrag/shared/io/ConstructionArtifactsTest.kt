package com.youtu.graphrag.shared.io

import org.junit.Assume.assumeNoException
import java.io.IOException
import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.FutureTask
import java.util.concurrent.TimeUnit
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class ConstructionArtifactsTest {
    private val root = Files.createTempDirectory("graphrag-construction-prune")
    private val graphs = Files.createDirectory(root.resolve("graphs"))
    private val chunks = Files.createDirectory(root.resolve("chunks"))
    private val cache = Files.createDirectory(root.resolve("cache"))
    private val graph = graphs.resolve("foo_new.json")
    private val chunk = chunks.resolve("foo.txt")

    @Test
    fun `pruning preserves a dataset published while waiting for cache eviction`() {
        val otherGraph = graphs.resolve("foo_other_new.json")
        val otherChunks = chunks.resolve("foo_other.txt")
        val staleChunk = Files.writeString(chunks.resolve("foo_stale.txt"), "old")
        val prune = FutureTask { prune() }
        withArtifactLock(cache) {
            val worker = Thread(prune).apply { isDaemon = true }
            worker.start()
            val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
            while (worker.state != Thread.State.BLOCKED && !prune.isDone && System.nanoTime() < deadline) {
                Thread.sleep(1)
            }
            assertEquals(Thread.State.BLOCKED, worker.state)
            withConstructionLock(graphs) {
                Files.writeString(otherChunks, "other evidence")
                Files.writeString(otherGraph, "[]")
            }
        }

        prune.get(5, TimeUnit.SECONDS)
        assertEquals("other evidence", Files.readString(otherChunks))
        assertTrue(Files.exists(otherGraph))
        assertFalse(Files.exists(staleChunk))
    }

    @Test
    fun `pruning preserves a graph and chunks addressed through a directory alias`() {
        val alias = root.resolve("alias")
        try {
            Files.createSymbolicLink(alias, graphs)
        } catch (error: UnsupportedOperationException) {
            assumeNoException(error)
        } catch (error: IOException) {
            assumeNoException(error)
        }
        val customGraph = Files.writeString(alias.resolve("foo_custom.graphml"), "graph")
        val customChunks = Files.writeString(alias.resolve("foo_custom.graphml.chunks.txt"), "evidence")
        val staleGraph = Files.writeString(graphs.resolve("foo_stale.json"), "old")

        prune(customGraph, customChunks)

        assertEquals("graph", Files.readString(customGraph))
        assertEquals("evidence", Files.readString(customChunks))
        assertFalse(Files.exists(staleGraph))
    }

    private fun prune(
        graphFile: Path = graph,
        chunkFile: Path = chunk,
    ) = pruneConstructionArtifacts(
        dataset = "foo",
        graphFile = graphFile,
        chunkFile = chunkFile,
        graphsDir = graphs,
        chunksDir = chunks,
        logsDir = root.resolve("logs"),
        cache = cache,
        uploadedDir = root.resolve("uploaded"),
        configuredDatasets = emptySet(),
        configuredGraphs = emptySet(),
    )
}
