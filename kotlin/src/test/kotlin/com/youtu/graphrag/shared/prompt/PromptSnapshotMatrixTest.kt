package com.youtu.graphrag.shared.prompt

import com.fasterxml.jackson.databind.ObjectMapper
import com.fasterxml.jackson.module.kotlin.registerKotlinModule
import com.youtu.graphrag.shared.config.ConfigManager
import com.youtu.graphrag.shared.constructor.KTBuilder
import com.youtu.graphrag.shared.decomposer.GraphQ
import com.youtu.graphrag.shared.graph.GraphNode
import com.youtu.graphrag.shared.graph.GraphRelationship
import com.youtu.graphrag.shared.llm.LlmClient
import com.youtu.graphrag.shared.retriever.IrcotPromptSource
import com.youtu.graphrag.shared.retriever.KTRetriever
import java.nio.file.Files
import java.nio.file.Path
import java.security.MessageDigest
import kotlin.io.path.createDirectories
import kotlin.io.path.pathString
import kotlin.io.path.writeText
import kotlin.test.Test
import kotlin.test.assertEquals

class PromptSnapshotMatrixTest {
    private val mapper = ObjectMapper().registerKotlinModule()

    @Test
    fun `rendered prompt snapshot matrix matches expected dataset mode variants`() {
        val datasets = listOf("demo", "anony_chs", "anony_eng")
        val modes = listOf("noagent", "agent")
        val snapshots = linkedMapOf<String, String>()

        datasets.forEach { dataset ->
            modes.forEach { mode ->
                val root = Files.createTempDirectory("youtu-graphrag-prompt-matrix-$dataset-$mode")
                val env = createFixtureEnv(root = root, dataset = dataset)
                val question = questionForDataset(dataset)
                val query = queryForDataset(dataset)
                val context = contextForDataset(dataset)

                val config = createConfig(env = env, mode = mode)

                val constructionPrompt = renderConstructionPrompt(dataset = dataset, mode = mode, config = config, env = env)
                val decompositionPrompt =
                    renderDecompositionPrompt(dataset = dataset, config = config, schemaPath = env.schemaPath, question = question)
                val retriever = createRetriever(dataset = dataset, mode = mode, config = config, env = env)
                val retrievalPrompt = retriever.generatePrompt(question = question, context = context)
                val ircotBackendPrompt =
                    retriever.generateIrcotPrompt(
                        currentQuery = query,
                        originalQuestion = question,
                        context = context,
                        previousThoughts = "none",
                        step = 2,
                        promptSource = IrcotPromptSource.BACKEND,
                    )
                val ircotMainPrompt =
                    retriever.generateIrcotPrompt(
                        currentQuery = query,
                        originalQuestion = question,
                        context = context,
                        previousThoughts = "none",
                        step = 3,
                        promptSource = IrcotPromptSource.MAIN,
                    )

                snapshots["$dataset.$mode.construction"] = sha256(constructionPrompt)
                snapshots["$dataset.$mode.decomposition"] = sha256(decompositionPrompt)
                snapshots["$dataset.$mode.retrieval"] = sha256(retrievalPrompt)
                snapshots["$dataset.$mode.retrieval.ircot_backend"] = sha256(ircotBackendPrompt)
                snapshots["$dataset.$mode.retrieval.ircot_main"] = sha256(ircotMainPrompt)

                val sourceConfig = createConfig(env = env, mode = mode)
                sourceConfig.overrideConfig(
                    mapOf(
                        "prompts" to
                            mapOf(
                                "retrieval" to
                                    mapOf(
                                        "ircot_backend" to "BACKEND::{original_question}::{current_iteration_query}::{step}",
                                        "ircot_main" to "MAIN::{current_query}::{step}",
                                    ),
                            ),
                    ),
                )
                val sourceRetriever = createRetriever(dataset = dataset, mode = mode, config = sourceConfig, env = env)
                val explicitBackendPrompt =
                    sourceRetriever.generateIrcotPrompt(
                        currentQuery = query,
                        originalQuestion = question,
                        context = context,
                        previousThoughts = "none",
                        step = 4,
                        promptSource = IrcotPromptSource.BACKEND,
                    )
                val explicitMainPrompt =
                    sourceRetriever.generateIrcotPrompt(
                        currentQuery = query,
                        originalQuestion = question,
                        context = context,
                        previousThoughts = "none",
                        step = 5,
                        promptSource = IrcotPromptSource.MAIN,
                    )

                snapshots["$dataset.$mode.retrieval.ircot_backend_explicit"] = sha256(explicitBackendPrompt)
                snapshots["$dataset.$mode.retrieval.ircot_main_explicit"] = sha256(explicitMainPrompt)
            }
        }

        assertEquals(42, snapshots.size)
        assertEquals(
            EXPECTED_HASHES,
            snapshots,
            "Snapshot mismatch. Actual hashes:\n${snapshots.entries.joinToString("\n") { (k, v) -> "\"$k\" to \"$v\"," }}",
        )
    }

    private fun createConfig(
        env: FixtureEnv,
        mode: String,
    ): ConfigManager {
        val config = ConfigManager("config/base_config.json")
        config.overrideConfig(
            mapOf(
                "construction" to mapOf("mode" to mode),
                "triggers" to mapOf("mode" to mode),
                "datasets" to
                    mapOf(
                        env.dataset to
                            mapOf(
                                "corpus_path" to env.corpusPath.pathString,
                                "qa_path" to env.qaPath.pathString,
                                "schema_path" to env.schemaPath.pathString,
                                "graph_output" to env.graphPath.pathString,
                            ),
                    ),
            ),
        )
        return config
    }

    private fun renderConstructionPrompt(
        dataset: String,
        mode: String,
        config: ConfigManager,
        env: FixtureEnv,
    ): String {
        var observedPrompt = ""
        val builder =
            KTBuilder(
                datasetName = dataset,
                schemaPath = env.schemaPath.pathString,
                mode = mode,
                config = config,
                rootDir = env.root,
                llmClient =
                    object : LlmClient {
                        override fun complete(prompt: String): String {
                            if (prompt.startsWith("Generate names and summaries")) return "[]"
                            observedPrompt = prompt
                            return """
                                {
                                  "attributes": {"PERSON#1": ["role: leader"]},
                                  "triples": [["PERSON#1", "related_to", "ORG#1"]],
                                  "entity_types": {"PERSON#1": "person", "ORG#1": "organization"}
                                }
                                """.trimIndent()
                        }
                    },
            )
        builder.buildKnowledgeGraph(env.corpusPath.pathString)
        return observedPrompt
    }

    private fun renderDecompositionPrompt(
        dataset: String,
        config: ConfigManager,
        schemaPath: Path,
        question: String,
    ): String {
        var observedPrompt = ""
        val graphQ =
            GraphQ(
                datasetName = dataset,
                config = config,
                llmClient =
                    object : LlmClient {
                        override fun complete(prompt: String): String {
                            observedPrompt = prompt
                            return ""
                        }
                    },
            )
        graphQ.decompose(question, schemaPath.pathString)
        return observedPrompt
    }

    private fun createRetriever(
        dataset: String,
        mode: String,
        config: ConfigManager,
        env: FixtureEnv,
    ): KTRetriever =
        KTRetriever.createAndBuild(
            datasetName = dataset,
            graphPath = env.graphPath.pathString,
            recallPaths = 1,
            schemaPath = env.schemaPath.pathString,
            topK = 5,
            mode = mode,
            config = config,
            rootDir = env.root,
        )

    private fun createFixtureEnv(
        root: Path,
        dataset: String,
    ): FixtureEnv {
        val schemaPath = root.resolve("schemas/$dataset.json").also { it.parent.createDirectories() }
        val corpusPath = root.resolve("data/${dataset}_corpus.json").also { it.parent.createDirectories() }
        val qaPath = root.resolve("data/$dataset.json").also { it.parent.createDirectories() }
        val graphPath = root.resolve("output/graphs/${dataset}_new.json").also { it.parent.createDirectories() }
        val chunksPath = root.resolve("output/chunks/$dataset.txt").also { it.parent.createDirectories() }

        schemaPath.writeText("""{"Nodes":["person","organization"],"Relations":["related_to"],"Attributes":["name"]}""")
        mapper.writeValue(
            corpusPath.toFile(),
            listOf(
                mapOf(
                    "title" to "Doc",
                    "text" to chunkForDataset(dataset),
                ),
            ),
        )
        qaPath.writeText("[]")
        mapper.writeValue(
            graphPath.toFile(),
            listOf(
                GraphRelationship(
                    startNode = GraphNode(label = "person", properties = mapOf("name" to "PERSON#1", "chunk id" to "0")),
                    relation = "related_to",
                    endNode = GraphNode(label = "organization", properties = mapOf("name" to "ORG#1", "chunk id" to "0")),
                ),
            ),
        )
        chunksPath.writeText("id:0\tChunk: ${chunkForDataset(dataset)}\n")

        return FixtureEnv(
            root = root,
            dataset = dataset,
            schemaPath = schemaPath,
            corpusPath = corpusPath,
            qaPath = qaPath,
            graphPath = graphPath,
        )
    }

    private fun chunkForDataset(dataset: String): String =
        when (dataset) {
            "anony_chs" -> "PERSON#1在LOCATION#1策划行动。"
            "anony_eng" -> "PERSON#1 planned an operation at LOCATION#1."
            else -> "Alice leads Project Alpha in Tokyo."
        }

    private fun questionForDataset(dataset: String): String =
        when (dataset) {
            "anony_chs" -> "PERSON#1是谁？"
            "anony_eng" -> "Who is PERSON#1?"
            else -> "Who leads Project Alpha?"
        }

    private fun queryForDataset(dataset: String): String =
        when (dataset) {
            "anony_chs" -> "PERSON#1 相关事件"
            "anony_eng" -> "PERSON#1 related events"
            else -> "Project Alpha leader"
        }

    private fun contextForDataset(dataset: String): String =
        when (dataset) {
            "anony_chs" -> "PERSON#1在LOCATION#1策划行动。"
            "anony_eng" -> "PERSON#1 planned an operation at LOCATION#1."
            else -> "Project Alpha is led by Alice."
        }

    private fun sha256(value: String): String =
        MessageDigest
            .getInstance("SHA-256")
            .digest(value.toByteArray(Charsets.UTF_8))
            .joinToString("") { byte -> "%02x".format(byte) }

    private data class FixtureEnv(
        val root: Path,
        val dataset: String,
        val schemaPath: Path,
        val corpusPath: Path,
        val qaPath: Path,
        val graphPath: Path,
    )

    private companion object {
        val EXPECTED_HASHES: Map<String, String> =
            mapOf(
                "demo.noagent.construction" to "2485f0c6946bce39487fc1bcb9c8d69f65e8bd19053253109a3509fa5652bc5c",
                "demo.noagent.decomposition" to "a1317730a4f1e6fca07975f86dd21c0d99881405662702083dc088d9da4f51f3",
                "demo.noagent.retrieval" to "79d3eb9d158de7070c25da96be7702769d7b710aeffbc53de6717c5628d25602",
                "demo.noagent.retrieval.ircot_backend" to "901cdd4b8156c8fb980d3591e45c34c9ded6666654f9699923fca0eecdba143b",
                "demo.noagent.retrieval.ircot_main" to "111f27fd1b84b329238a7fbcedcdf82b0c02b91dc0893cd548d57c7f2e1481be",
                "demo.noagent.retrieval.ircot_backend_explicit" to "45bb301c6f32632876641c08aace5611c9a3942ff180b2095b8974c27150a203",
                "demo.noagent.retrieval.ircot_main_explicit" to "fa54c3a5157c89fdd020c2d0eb4a296bb983a0f14ea4e3359767b8389b3a98a6",
                "demo.agent.construction" to "8e2644cef96f8e8a2da1cda3ac373fbe2b257e9a0d59b511a2a15904da73c0ae",
                "demo.agent.decomposition" to "a1317730a4f1e6fca07975f86dd21c0d99881405662702083dc088d9da4f51f3",
                "demo.agent.retrieval" to "79d3eb9d158de7070c25da96be7702769d7b710aeffbc53de6717c5628d25602",
                "demo.agent.retrieval.ircot_backend" to "901cdd4b8156c8fb980d3591e45c34c9ded6666654f9699923fca0eecdba143b",
                "demo.agent.retrieval.ircot_main" to "111f27fd1b84b329238a7fbcedcdf82b0c02b91dc0893cd548d57c7f2e1481be",
                "demo.agent.retrieval.ircot_backend_explicit" to "45bb301c6f32632876641c08aace5611c9a3942ff180b2095b8974c27150a203",
                "demo.agent.retrieval.ircot_main_explicit" to "fa54c3a5157c89fdd020c2d0eb4a296bb983a0f14ea4e3359767b8389b3a98a6",
                "anony_chs.noagent.construction" to "11440cc13e33ab96d2c85aebfa54e96b0a07e1a0cf09e917c960bd31768ae30b",
                "anony_chs.noagent.decomposition" to "0b7cd2b59824ad6bd56a9657957e9b9a3b2953661fe335e9954e911af298bea5",
                "anony_chs.noagent.retrieval" to "672d71cf5754c6b5ded01caf3201eef2ab193248c2088f7c036b45e2653901a6",
                "anony_chs.noagent.retrieval.ircot_backend" to "4b3cb79d7a6d87cf3330dcf4eb82ff58063ca325eeb843fbc324d5fae3d12e5b",
                "anony_chs.noagent.retrieval.ircot_main" to "a817834d2165e3cf9f0b0b8f5ab218345357c7a5005cd8858851dfe364cd2c98",
                "anony_chs.noagent.retrieval.ircot_backend_explicit" to "5cff186d3475e538534b6b95231e7cc61f205ce79e781b35b37186550a89d12e",
                "anony_chs.noagent.retrieval.ircot_main_explicit" to "af899725bea35459781a716af8a23e35dd00c45827268f5f93e506085ad5b610",
                "anony_chs.agent.construction" to "19c5308754ffd583f8e4fc32f928b51b4181fa1df57d4f4c50d3ae622b222869",
                "anony_chs.agent.decomposition" to "0b7cd2b59824ad6bd56a9657957e9b9a3b2953661fe335e9954e911af298bea5",
                "anony_chs.agent.retrieval" to "672d71cf5754c6b5ded01caf3201eef2ab193248c2088f7c036b45e2653901a6",
                "anony_chs.agent.retrieval.ircot_backend" to "4b3cb79d7a6d87cf3330dcf4eb82ff58063ca325eeb843fbc324d5fae3d12e5b",
                "anony_chs.agent.retrieval.ircot_main" to "a817834d2165e3cf9f0b0b8f5ab218345357c7a5005cd8858851dfe364cd2c98",
                "anony_chs.agent.retrieval.ircot_backend_explicit" to "5cff186d3475e538534b6b95231e7cc61f205ce79e781b35b37186550a89d12e",
                "anony_chs.agent.retrieval.ircot_main_explicit" to "af899725bea35459781a716af8a23e35dd00c45827268f5f93e506085ad5b610",
                "anony_eng.noagent.construction" to "d41a8fa9f57164450981614205030ce9595968ac6a0911f54dc7139e71ca1981",
                "anony_eng.noagent.decomposition" to "d14599f4149d1ca68709ef3c4d9eec02ad21ea720c4d54458818f98604809d13",
                "anony_eng.noagent.retrieval" to "19f46944724e6573276e2c3994216503240cac39ba4f9da7ca9a73bd044417ae",
                "anony_eng.noagent.retrieval.ircot_backend" to "882e238d63ca788bc58a0d2ba0bed6e5c2da05519d60d38eda26305333877cf6",
                "anony_eng.noagent.retrieval.ircot_main" to "3e59fa5d5cb475405b1b4bc5b44baac5b3b5b84e3f4990ce87948c15c56616fb",
                "anony_eng.noagent.retrieval.ircot_backend_explicit" to "23cc124316fac1c5098f87f8f449eebda7d4b8ecd9529ac79f4e06154bdf7152",
                "anony_eng.noagent.retrieval.ircot_main_explicit" to "9f85d52f354a98c51205a5b8d324d6f6e494f70a011216ffe5c161552bbf3838",
                "anony_eng.agent.construction" to "4dbd1d96ee5f21dda9611c85a6c19b570368269dbfc6ce34c743df0d9dadab61",
                "anony_eng.agent.decomposition" to "d14599f4149d1ca68709ef3c4d9eec02ad21ea720c4d54458818f98604809d13",
                "anony_eng.agent.retrieval" to "19f46944724e6573276e2c3994216503240cac39ba4f9da7ca9a73bd044417ae",
                "anony_eng.agent.retrieval.ircot_backend" to "882e238d63ca788bc58a0d2ba0bed6e5c2da05519d60d38eda26305333877cf6",
                "anony_eng.agent.retrieval.ircot_main" to "3e59fa5d5cb475405b1b4bc5b44baac5b3b5b84e3f4990ce87948c15c56616fb",
                "anony_eng.agent.retrieval.ircot_backend_explicit" to "23cc124316fac1c5098f87f8f449eebda7d4b8ecd9529ac79f4e06154bdf7152",
                "anony_eng.agent.retrieval.ircot_main_explicit" to "9f85d52f354a98c51205a5b8d324d6f6e494f70a011216ffe5c161552bbf3838",
            )
    }
}
