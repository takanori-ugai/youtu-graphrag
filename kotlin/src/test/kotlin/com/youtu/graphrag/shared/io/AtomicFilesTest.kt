package com.youtu.graphrag.shared.io

import java.io.IOException
import java.nio.file.Files
import java.nio.file.attribute.PosixFilePermissions
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse

class AtomicFilesTest {
    @Test
    fun `publishing a pair restores the old first file if the second move fails`() {
        val root = Files.createTempDirectory("graphrag-publish-rollback")
        val first = root.resolve("chunks.txt")
        val second = root.resolve("graph.json")
        Files.writeString(first, "old chunks")
        Files.createDirectory(second)
        val existingGraph = second.resolve("existing.json")
        Files.writeString(existingGraph, "old graph")
        val posix = Files.getFileStore(first).supportsFileAttributeView("posix")
        val permissions = PosixFilePermissions.fromString("rw-r-----")
        if (posix) Files.setPosixFilePermissions(first, permissions)

        withStagedFile(first) { staged ->
            Files.writeString(staged, "new chunks")
            withStagedFile(root.resolve("replacement.json")) { stagedGraph ->
                Files.writeString(stagedGraph, "new graph")
                assertFailsWith<IOException> {
                    publishFilePair(staged, first, stagedGraph, second)
                }
                // The first move consumed the staged file before rollback restored the target.
                assertFalse(Files.exists(staged))
                assertEquals("new graph", Files.readString(stagedGraph))
            }
        }

        assertEquals("old chunks", Files.readString(first))
        assertEquals("old graph", Files.readString(existingGraph))
        if (posix) assertEquals(permissions, Files.getPosixFilePermissions(first))
    }

    @Test
    fun `atomic write preserves existing permissions`() {
        val first = Files.createTempFile("graphrag-permissions", ".txt")
        val posix = Files.getFileStore(first).supportsFileAttributeView("posix")
        val permissions = PosixFilePermissions.fromString("rw-r-----")
        if (posix) Files.setPosixFilePermissions(first, permissions)
        writeAtomically(first) { Files.writeString(it, "updated") }
        assertEquals("updated", Files.readString(first))
        if (posix) assertEquals(permissions, Files.getPosixFilePermissions(first))
    }
}
