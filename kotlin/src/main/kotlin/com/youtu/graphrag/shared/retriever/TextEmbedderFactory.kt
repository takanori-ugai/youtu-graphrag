package com.youtu.graphrag.shared.retriever

import com.fasterxml.jackson.databind.ObjectMapper
import com.fasterxml.jackson.module.kotlin.registerKotlinModule
import com.youtu.graphrag.shared.config.ConfigManager
import dev.langchain4j.data.segment.TextSegment
import dev.langchain4j.model.embedding.onnx.allminilml6v2.AllMiniLmL6V2EmbeddingModel
import io.github.oshai.kotlinlogging.KotlinLogging
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.time.Duration

class OpenAiTextEmbedder(
    private val modelName: String,
    private val baseUrl: String,
    private val apiKey: String,
    override val dimensions: Int,
    internal val fallback: TextEmbedder,
    private val timeout: Duration = Duration.ofSeconds(30),
    private val httpClient: HttpClient = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(10)).build(),
    private val objectMapper: ObjectMapper = ObjectMapper().registerKotlinModule(),
) : TextEmbedder {
    private val logger = KotlinLogging.logger {}
    override val modelTag: String = "openai:$modelName:$dimensions@${baseUrl.trimEnd('/')}"

    override fun embed(text: String): FloatArray =
        try {
            embedRemote(text)
        } catch (error: RemoteEmbeddingUnavailable) {
            logger.warn(error) { "OpenAI-compatible embedding request failed. Falling back to hash embedder." }
            fallback.embed(text)
        }

    internal fun embedRemote(text: String): FloatArray {
        if (text.isBlank()) {
            return FloatArray(dimensions)
        }

        return runCatching {
            val payload =
                linkedMapOf<String, Any>(
                    "model" to modelName,
                    "input" to text,
                )
            val body = objectMapper.writeValueAsString(payload)
            val endpoint = toEmbeddingsEndpoint(baseUrl)
            val request =
                HttpRequest
                    .newBuilder()
                    .uri(URI.create(endpoint))
                    .timeout(timeout)
                    .header("Authorization", "Bearer $apiKey")
                    .header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(body))
                    .build()
            val response = httpClient.send(request, HttpResponse.BodyHandlers.ofString())
            if (response.statusCode() !in 200..299) {
                error("Embedding endpoint returned status=${response.statusCode()}")
            }
            parseEmbedding(response.body())
        }.getOrElse { error ->
            if (error is InterruptedException || error is java.util.concurrent.CancellationException) throw error
            if (error !is Exception) throw error
            throw RemoteEmbeddingUnavailable(error)
        }
    }

    internal fun strictEmbedder(): TextEmbedder =
        object : TextEmbedder {
            override val dimensions = this@OpenAiTextEmbedder.dimensions
            override val modelTag = "${this@OpenAiTextEmbedder.modelTag}:remote-only"

            override fun embed(text: String): FloatArray = embedRemote(text)
        }

    private fun parseEmbedding(responseBody: String): FloatArray {
        val root = objectMapper.readTree(responseBody)
        val data = root.path("data")
        if (!data.isArray || data.isEmpty) {
            error("Embedding response contains empty data field")
        }
        val first = data.first()
        val embeddingNode = first.path("embedding")
        if (!embeddingNode.isArray || embeddingNode.isEmpty) {
            error("Embedding response contains empty embedding vector")
        }

        val vector = FloatArray(embeddingNode.size())
        for (index in 0 until embeddingNode.size()) {
            vector[index] = embeddingNode[index].asDouble().toFloat()
        }
        return normalizeDimensions(vector)
    }

    private fun normalizeDimensions(vector: FloatArray): FloatArray {
        if (vector.size == dimensions) {
            return vector
        }
        if (vector.size > dimensions) {
            return vector.copyOf(dimensions)
        }

        val normalized = FloatArray(dimensions)
        vector.copyInto(normalized)
        return normalized
    }

    private fun toEmbeddingsEndpoint(rawBaseUrl: String): String {
        val trimmed = rawBaseUrl.trimEnd('/')
        return if (trimmed.endsWith("/embeddings")) trimmed else "$trimmed/embeddings"
    }
}

internal class RemoteEmbeddingUnavailable(
    cause: Exception,
) : RuntimeException(cause)

internal object MiniLmTextEmbedder : TextEmbedder {
    private val embeddingModel by lazy { AllMiniLmL6V2EmbeddingModel() }
    override val dimensions = 384
    override val modelTag = "onnx:all-MiniLM-L6-v2"
    val modelNames = setOf("all-MiniLM-L6-v2", "sentence-transformers/all-MiniLM-L6-v2")

    override fun embed(text: String): FloatArray = embedAll(listOf(text)).single()

    override fun embedAll(texts: List<String>): List<FloatArray> {
        val nonBlank = texts.filter { it.isNotBlank() }
        val embedded =
            if (nonBlank.isEmpty()) {
                emptyList()
            } else {
                embeddingModel.embedAll(nonBlank.map(TextSegment::from)).content().map { it.vector() }
            }.iterator()
        return texts.map { text -> if (text.isBlank()) FloatArray(dimensions) else embedded.next() }
    }
}

object RetrieverEmbedderFactory {
    private val logger = KotlinLogging.logger {}

    fun fromConfig(
        config: ConfigManager,
        env: Map<String, String> = System.getenv(),
        defaultModelName: String = config.embeddings.modelName,
        explicitModelName: String? = null,
    ): TextEmbedder {
        val modelName = explicitModelName ?: env.firstNonBlank("EMBEDDING_MODEL") ?: defaultModelName
        val dimensions =
            env.firstNonBlank("EMBEDDING_DIMENSIONS")?.toIntOrNull()?.coerceAtLeast(1)
                ?: config.embeddings.dimensions.coerceAtLeast(1)
        val fallback = HashTextEmbedder(dimensions = dimensions, modelName = modelName)
        val provider = (env.firstNonBlank("EMBEDDING_PROVIDER") ?: config.embeddings.provider).lowercase()

        return when (provider) {
            "minilm" -> {
                require(modelName in MiniLmTextEmbedder.modelNames) {
                    "The minilm provider supports all-MiniLM-L6-v2. Configure another embedding provider for '$modelName'."
                }
                MiniLmTextEmbedder
            }

            "openai",
            "openai_compatible",
            -> {
                createOpenAiEmbedder(config, env, modelName, dimensions, fallback)
            }

            else -> {
                fallback
            }
        }
    }

    private fun createOpenAiEmbedder(
        config: ConfigManager,
        env: Map<String, String>,
        modelName: String,
        dimensions: Int,
        fallback: TextEmbedder,
    ): TextEmbedder {
        val apiKey = env.firstNonBlank("EMBEDDING_API_KEY", "OPENAI_API_KEY", "LLM_API_KEY")
        if (apiKey.isNullOrBlank()) {
            logger.warn { "EMBEDDING_PROVIDER=openai but no embedding API key was configured. Using hash embedder fallback." }
            return fallback
        }

        val baseUrl =
            env.firstNonBlank("EMBEDDING_BASE_URL", "OPENAI_BASE_URL", "LLM_BASE_URL")
                ?: config.embeddings.baseUrl

        return OpenAiTextEmbedder(
            modelName = modelName,
            baseUrl = baseUrl,
            apiKey = apiKey,
            dimensions = dimensions,
            fallback = fallback,
        )
    }

    private fun Map<String, String>.firstNonBlank(vararg keys: String): String? =
        keys
            .asSequence()
            .mapNotNull { key -> this[key]?.trim() }
            .firstOrNull { value -> value.isNotBlank() }
}
