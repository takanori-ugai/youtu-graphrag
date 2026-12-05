package com.youtu.graphrag.shared.io

import java.io.IOException
import java.nio.file.Files
import java.nio.file.attribute.PosixFilePermissions
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

class AtomicFilesTest {
    @Test
    fun `publishing a pair restores the old first file if the second move fails`() {
        val root = Files.createTempDirectory("graphrag-publish-rollback")
        val first = root.resolve("chunks.txt")
        val second = root.resolve("graph.json")
        Files.writeString(first, "old chunks")
        Files.writeString(second, "old graph")
        val posix = Files.getFileStore(first).supportsFileAttributeView("posix")
        val permissions = PosixFilePermissions.fromString("rw-r-----")
        if (posix) Files.setPosixFilePermissions(first, permissions)

        withStagedFile(first) { staged ->
            Files.writeString(staged, "new chunks")
            assertFailsWith<IOException> {
                publishFilePair(staged, first, root.resolve("missing-stage"), second)
            }
        }

        assertEquals("old chunks", Files.readString(first))
        assertEquals("old graph", Files.readString(second))
        if (posix) assertEquals(permissions, Files.getPosixFilePermissions(first))

        writeAtomically(first) { Files.writeString(it, "updated") }
        assertEquals("updated", Files.readString(first))
        if (posix) assertEquals(permissions, Files.getPosixFilePermissions(first))
    }
}
