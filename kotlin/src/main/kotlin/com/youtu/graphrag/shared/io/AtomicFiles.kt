package com.youtu.graphrag.shared.io

import io.github.oshai.kotlinlogging.KotlinLogging
import java.nio.channels.FileChannel
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.LinkOption
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.nio.file.StandardOpenOption
import java.nio.file.attribute.PosixFileAttributeView

private val logger = KotlinLogging.logger {}

private val artifactLocks = Array(64) { Any() }
private val constructionLocks = Array(64) { Any() }

internal fun <T> withArtifactLock(
    path: Path,
    shared: Boolean = false,
    action: () -> T,
): T = withFileLock(path, shared, artifactLocks, action)

// Construction publication can take a chunk lock while holding this lock.
internal fun <T> withConstructionLock(
    graphsDir: Path,
    action: () -> T,
): T {
    if (!Files.isDirectory(graphsDir)) Files.createDirectories(graphsDir)
    return withFileLock(graphsDir.toRealPath().resolve("construction"), false, constructionLocks, action)
}

private fun <T> withFileLock(
    path: Path,
    shared: Boolean,
    locks: Array<Any>,
    action: () -> T,
): T {
    val absolute = path.toAbsolutePath().normalize()
    val target =
        absolute.parent
            .toFile()
            .canonicalFile
            .toPath()
            .resolve(absolute.fileName)
    val lockFile = target.resolveSibling(".${target.fileName}.graphrag.lock")
    return synchronized(locks[Math.floorMod(target.hashCode(), locks.size)]) {
        Files.createDirectories(lockFile.parent)
        if (shared) {
            if (!Files.exists(lockFile)) {
                FileChannel.open(lockFile, StandardOpenOption.CREATE, StandardOpenOption.WRITE).close()
            }
            FileChannel.open(lockFile, StandardOpenOption.READ).use { channel ->
                channel.lock(0L, Long.MAX_VALUE, true).use { action() }
            }
        } else {
            FileChannel.open(lockFile, StandardOpenOption.CREATE, StandardOpenOption.WRITE).use { channel ->
                channel.lock().use { action() }
            }
        }
    }
}

internal fun <T> withStagedFile(
    target: Path,
    action: (Path) -> T,
): T {
    val directory = target.toAbsolutePath().parent
    Files.createDirectories(directory)
    require(!Files.isDirectory(target, LinkOption.NOFOLLOW_LINKS)) { "Output path is a directory: $target" }
    val staged = Files.createTempFile(directory, ".graphrag-", ".tmp")
    try {
        return action(staged)
    } finally {
        deleteTemporaryFile(staged)
    }
}

internal fun writeAtomically(
    target: Path,
    write: (Path) -> Unit,
) {
    withStagedFile(target) { staged ->
        write(staged)
        preservePermissions(staged, target)
        moveReplacing(staged, target)
    }
}

/** Publish two already-written files, restoring the first target if the second move fails. */
internal fun publishFilePair(
    firstStaged: Path,
    firstTarget: Path,
    secondStaged: Path,
    secondTarget: Path,
) {
    val backup = Files.createTempFile(firstTarget.toAbsolutePath().parent, ".graphrag-backup-", ".tmp")
    var keepBackup = false
    try {
        val hadFirst = Files.exists(firstTarget, LinkOption.NOFOLLOW_LINKS)
        if (hadFirst) {
            Files.copy(
                firstTarget,
                backup,
                StandardCopyOption.REPLACE_EXISTING,
                StandardCopyOption.COPY_ATTRIBUTES,
                LinkOption.NOFOLLOW_LINKS,
            )
        }
        preservePermissions(firstStaged, firstTarget)
        preservePermissions(secondStaged, secondTarget)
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
        if (!keepBackup) deleteTemporaryFile(backup)
    }
}

private fun deleteTemporaryFile(path: Path) {
    try {
        Files.deleteIfExists(path)
    } catch (error: Exception) {
        logger.warn(error) { "Failed to remove temporary artifact '$path'" }
    }
}

private fun preservePermissions(
    staged: Path,
    target: Path,
) {
    if (!Files.isRegularFile(target, LinkOption.NOFOLLOW_LINKS)) return
    val view = Files.getFileAttributeView(target, PosixFileAttributeView::class.java, LinkOption.NOFOLLOW_LINKS)
    if (view != null) Files.setPosixFilePermissions(staged, view.readAttributes().permissions())
}

private fun moveReplacing(
    source: Path,
    target: Path,
) {
    try {
        Files.move(source, target, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
    } catch (_: AtomicMoveNotSupportedException) {
        Files.move(source, target, StandardCopyOption.REPLACE_EXISTING)
    }
}
