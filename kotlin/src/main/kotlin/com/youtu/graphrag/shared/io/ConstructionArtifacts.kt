package com.youtu.graphrag.shared.io

import java.nio.file.Files
import java.nio.file.LinkOption
import java.nio.file.NoSuchFileException
import java.nio.file.Path
import kotlin.io.path.exists
import kotlin.io.path.isDirectory
import kotlin.io.path.listDirectoryEntries
import kotlin.io.path.name

internal fun constructionChunkPath(
    defaultGraph: Path,
    defaultChunks: Path,
    graph: Path,
): Path =
    if (defaultGraph.toFile().canonicalFile == graph.toFile().canonicalFile) {
        defaultChunks
    } else {
        graph.resolveSibling("${graph.fileName}.chunks.txt")
    }

internal fun pruneConstructionArtifacts(
    dataset: String,
    graphFile: Path,
    chunkFile: Path,
    graphsDir: Path,
    chunksDir: Path,
    logsDir: Path,
    cache: Path,
    uploadedDir: Path,
    configuredDatasets: Set<String>,
    configuredGraphs: Set<Path>,
) {
    withArtifactLock(cache) { deleteArtifactTree(cache) }
    withConstructionLock(graphsDir) {
        val prefix = "${dataset}_"
        val datasetNames =
            (
                configuredDatasets +
                    graphsDir.entries().mapNotNull {
                        it.name.takeIf { name -> name.endsWith("_new.json") }?.removeSuffix("_new.json")
                    } + uploadedDir.entries().filter { it.resolve("corpus.json").exists() }.map { it.name }
            ) - dataset

        fun isOtherDataset(name: String): Boolean = datasetNames.any { other -> name == "$other.txt" || name.startsWith("${other}_") }

        val configuredChunks = configuredGraphs.map { it.resolveSibling("${it.fileName}.chunks.txt") }
        val preserved = (configuredGraphs + configuredChunks + listOf(graphFile, chunkFile)).map { it.realArtifactPath() }.toSet()
        for (entry in logsDir.entries()) {
            if (entry.name.startsWith(prefix) && entry.name.endsWith(".log") && !isOtherDataset(entry.name)) {
                deleteArtifactTree(entry)
            }
        }
        for (entry in chunksDir.entries() + graphsDir.entries()) {
            if (entry.name.startsWith(prefix) &&
                !entry.name.endsWith("_new.json") &&
                !isOtherDataset(entry.name) &&
                preserved.none { it.startsWith(entry.realArtifactPath()) }
            ) {
                deleteArtifactTree(entry)
            }
        }
    }
}

private fun Path.realArtifactPath(): Path =
    try {
        toRealPath()
    } catch (_: NoSuchFileException) {
        toFile().canonicalFile.toPath()
    }

private fun Path.entries(): List<Path> = if (isDirectory()) listDirectoryEntries() else emptyList()

private fun deleteArtifactTree(path: Path) {
    if (!Files.exists(path, LinkOption.NOFOLLOW_LINKS)) return
    Files.walk(path).use { paths ->
        paths.sorted(Comparator.reverseOrder()).forEach { Files.deleteIfExists(it) }
    }
}
