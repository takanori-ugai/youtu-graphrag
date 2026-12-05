package com.youtu.graphrag.shared.io

import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.LinkOption
import java.nio.file.Path
import java.nio.file.StandardCopyOption

private val artifactLocks = Array(64) { Any() }

internal fun <T> withArtifactLock(path: Path, action: () -> T): T {
    val hash = path.toAbsolutePath().normalize().hashCode()
    return synchronized(artifactLocks[Math.floorMod(hash, artifactLocks.size)], action)
}

internal fun <T> withStagedFile(target: Path, action: (Path) -> T): T {
    val directory = target.toAbsolutePath().parent
    Files.createDirectories(directory)
    require(!Files.isDirectory(target, LinkOption.NOFOLLOW_LINKS)) { "Output path is a directory: $target" }
    val staged = Files.createTempFile(directory, ".graphrag-", ".tmp")
    try {
        return action(staged)
    } finally {
        Files.deleteIfExists(staged)
    }
}

internal fun writeAtomically(target: Path, write: (Path) -> Unit) {
    withStagedFile(target) { staged ->
        write(staged)
        moveReplacing(staged, target)
    }
}

/** Publish two already-written files, restoring the first target if the second move fails. */
internal fun publishFilePair(firstStaged: Path, firstTarget: Path, secondStaged: Path, secondTarget: Path) {
    val backup = Files.createTempFile(firstTarget.toAbsolutePath().parent, ".graphrag-backup-", ".tmp")
    var keepBackup = false
    try {
        val hadFirst = Files.exists(firstTarget, LinkOption.NOFOLLOW_LINKS)
        if (hadFirst) Files.copy(firstTarget, backup, StandardCopyOption.REPLACE_EXISTING, LinkOption.NOFOLLOW_LINKS)
        moveReplacing(firstStaged, firstTarget)
        try {
            moveReplacing(secondStaged, secondTarget)
        } catch (error: Exception) {
            try {
                if (hadFirst) moveReplacing(backup, firstTarget) else Files.deleteIfExists(firstTarget)
            } catch (restoreError: Exception) {
                keepBackup = hadFirst
                error.addSuppressed(restoreError)
                if (keepBackup) error.addSuppressed(IllegalStateException("Previous file remains at $backup"))
            }
            throw error
        }
    } finally {
        if (!keepBackup) Files.deleteIfExists(backup)
    }
}

private fun moveReplacing(source: Path, target: Path) {
    try {
        Files.move(source, target, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
    } catch (_: AtomicMoveNotSupportedException) {
        Files.move(source, target, StandardCopyOption.REPLACE_EXISTING)
    }
}
