package com.example.eggplant_kdthesis

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.exp
import kotlin.math.roundToInt

data class ClassificationResult(
    val label: String,
    val confidence: Float,
    val inferenceTimeMs: Double,
    val allScores: List<Pair<String, Float>>
)

data class BenchmarkSummary(
    val meanMs: Double,
    val medianMs: Double,
    val minMs: Double,
    val maxMs: Double,
    val warmupRuns: Int,
    val timedRuns: Int
)

class EggplantClassifier(
    context: Context,
    val modelAssetName: String,
    labelsAssetName: String = "labels.txt",
    numThreads: Int = 4
) : AutoCloseable {

    companion object {
        const val INPUT_SIZE = 224
        private const val CHANNELS = 3
    }

    private val interpreter: Interpreter
    private val labels: List<String>

    val inputDataType: DataType
    val outputDataType: DataType
    private val inputScale: Float
    private val inputZeroPoint: Int
    private val outputScale: Float
    private val outputZeroPoint: Int
    private val numClasses: Int

    private val inputBuffer: ByteBuffer
    private val pixelBuffer = IntArray(INPUT_SIZE * INPUT_SIZE)

    init {
        val modelBuffer = loadModelFile(context, modelAssetName)
        val options = Interpreter.Options().apply {
            setNumThreads(numThreads)
        }
        interpreter = Interpreter(modelBuffer, options)

        labels = context.assets.open(labelsAssetName).bufferedReader().useLines { lines ->
            lines.map { it.trim() }.filter { it.isNotEmpty() }.toList()
        }

        val inputTensor = interpreter.getInputTensor(0)
        inputDataType = inputTensor.dataType()
        val inQuant = inputTensor.quantizationParams()
        inputScale = inQuant.scale
        inputZeroPoint = inQuant.zeroPoint

        val outputTensor = interpreter.getOutputTensor(0)
        outputDataType = outputTensor.dataType()
        val outQuant = outputTensor.quantizationParams()
        outputScale = outQuant.scale
        outputZeroPoint = outQuant.zeroPoint
        numClasses = outputTensor.shape().last()

        val bytesPerChannel = when (inputDataType) {
            DataType.FLOAT32 -> 4
            DataType.INT8, DataType.UINT8 -> 1
            else -> throw IllegalArgumentException("Unsupported input tensor type: $inputDataType")
        }
        inputBuffer = ByteBuffer.allocateDirect(
            INPUT_SIZE * INPUT_SIZE * CHANNELS * bytesPerChannel
        ).order(ByteOrder.nativeOrder())
    }

    private fun loadModelFile(context: Context, assetName: String): MappedByteBuffer {
        context.assets.openFd(assetName).use { afd ->
            FileInputStream(afd.fileDescriptor).use { fis ->
                return fis.channel.map(
                    FileChannel.MapMode.READ_ONLY,
                    afd.startOffset,
                    afd.declaredLength
                )
            }
        }
    }

    private fun prepareInputBuffer(bitmap: Bitmap) {
        val softwareBitmap = if (bitmap.config == Bitmap.Config.ARGB_8888) {
            bitmap
        } else {
            bitmap.copy(Bitmap.Config.ARGB_8888, false)
        }

        val resized = if (softwareBitmap.width == INPUT_SIZE && softwareBitmap.height == INPUT_SIZE) {
            softwareBitmap
        } else {
            Bitmap.createScaledBitmap(softwareBitmap, INPUT_SIZE, INPUT_SIZE, true)
        }

        resized.getPixels(pixelBuffer, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)

        if (resized !== softwareBitmap) {
            resized.recycle()
        }
        if (softwareBitmap !== bitmap) {
            softwareBitmap.recycle()
        }

        inputBuffer.rewind()

        when (inputDataType) {
            DataType.FLOAT32 -> {
                for (pixel in pixelBuffer) {
                    val r = ((pixel shr 16) and 0xFF).toFloat()
                    val g = ((pixel shr 8) and 0xFF).toFloat()
                    val b = (pixel and 0xFF).toFloat()
                    inputBuffer.putFloat(r)
                    inputBuffer.putFloat(g)
                    inputBuffer.putFloat(b)
                }
            }

            DataType.INT8 -> {
                val scale = if (inputScale > 0f) inputScale else 1f
                for (pixel in pixelBuffer) {
                    val r = (pixel shr 16) and 0xFF
                    val g = (pixel shr 8) and 0xFF
                    val b = pixel and 0xFF
                    inputBuffer.put(quantizeInt8(r, scale, inputZeroPoint))
                    inputBuffer.put(quantizeInt8(g, scale, inputZeroPoint))
                    inputBuffer.put(quantizeInt8(b, scale, inputZeroPoint))
                }
            }

            DataType.UINT8 -> {
                val scale = if (inputScale > 0f) inputScale else 1f
                for (pixel in pixelBuffer) {
                    val r = (pixel shr 16) and 0xFF
                    val g = (pixel shr 8) and 0xFF
                    val b = pixel and 0xFF
                    inputBuffer.put(quantizeUint8(r, scale, inputZeroPoint))
                    inputBuffer.put(quantizeUint8(g, scale, inputZeroPoint))
                    inputBuffer.put(quantizeUint8(b, scale, inputZeroPoint))
                }
            }

            else -> throw IllegalStateException("Unsupported input DataType: $inputDataType")
        }
        inputBuffer.rewind()
    }

    private fun quantizeInt8(value: Int, scale: Float, zeroPoint: Int): Byte {
        return (value / scale + zeroPoint).roundToInt().coerceIn(-128, 127).toByte()
    }

    private fun quantizeUint8(value: Int, scale: Float, zeroPoint: Int): Byte {
        return (value / scale + zeroPoint).roundToInt().coerceIn(0, 255).toByte()
    }

    private fun runInferencePrepared(): Pair<FloatArray, Double> {
        inputBuffer.rewind()
        val logits: FloatArray
        val elapsedMs: Double

        when (outputDataType) {
            DataType.FLOAT32 -> {
                val output = Array(1) { FloatArray(numClasses) }
                val startNs = SystemClock.elapsedRealtimeNanos()
                interpreter.run(inputBuffer, output)
                elapsedMs = (SystemClock.elapsedRealtimeNanos() - startNs) / 1_000_000.0
                logits = output[0]
            }

            DataType.INT8 -> {
                val output = Array(1) { ByteArray(numClasses) }
                val startNs = SystemClock.elapsedRealtimeNanos()
                interpreter.run(inputBuffer, output)
                elapsedMs = (SystemClock.elapsedRealtimeNanos() - startNs) / 1_000_000.0
                val raw = output[0]
                logits = FloatArray(numClasses) { idx ->
                    (raw[idx].toInt() - outputZeroPoint) * outputScale
                }
            }

            DataType.UINT8 -> {
                val output = Array(1) { ByteArray(numClasses) }
                val startNs = SystemClock.elapsedRealtimeNanos()
                interpreter.run(inputBuffer, output)
                elapsedMs = (SystemClock.elapsedRealtimeNanos() - startNs) / 1_000_000.0
                val raw = output[0]
                logits = FloatArray(numClasses) { idx ->
                    ((raw[idx].toInt() and 0xFF) - outputZeroPoint) * outputScale
                }
            }

            else -> throw IllegalStateException("Unsupported output DataType: $outputDataType")
        }

        return logits to elapsedMs
    }

    private fun softmax(logits: FloatArray): FloatArray {
        val maxLogit = logits.maxOrNull() ?: 0f
        val exps = FloatArray(logits.size)
        var sum = 0.0
        for (i in logits.indices) {
            val e = exp((logits[i] - maxLogit).toDouble())
            exps[i] = e.toFloat()
            sum += e
        }
        return if (sum > 0.0) {
            FloatArray(logits.size) { i -> (exps[i] / sum).toFloat() }
        } else {
            FloatArray(logits.size)
        }
    }

    @Synchronized
    fun classify(bitmap: Bitmap): ClassificationResult {
        prepareInputBuffer(bitmap)
        val (logits, elapsedMs) = runInferencePrepared()
        val probs = softmax(logits)

        val scored = probs.indices.map { idx ->
            val name = labels.getOrElse(idx) { "Class_$idx" }
            name to probs[idx]
        }.sortedByDescending { it.second }

        val top = scored.firstOrNull() ?: ("Unknown" to 0f)
        return ClassificationResult(
            label = top.first,
            confidence = top.second,
            inferenceTimeMs = elapsedMs,
            allScores = scored
        )
    }

    @Synchronized
    fun benchmark(
        bitmap: Bitmap,
        warmupRuns: Int = 5,
        timedRuns: Int = 50
    ): BenchmarkSummary {
        prepareInputBuffer(bitmap)
        repeat(warmupRuns) {
            runInferencePrepared()
        }
        val times = DoubleArray(timedRuns) {
            runInferencePrepared().second
        }
        val sorted = times.sorted()
        val mean = times.average()
        val median = if (sorted.size % 2 == 0) {
            (sorted[sorted.size / 2 - 1] + sorted[sorted.size / 2]) / 2.0
        } else {
            sorted[sorted.size / 2]
        }
        return BenchmarkSummary(
            meanMs = mean,
            medianMs = median,
            minMs = sorted.first(),
            maxMs = sorted.last(),
            warmupRuns = warmupRuns,
            timedRuns = timedRuns
        )
    }

    override fun close() {
        interpreter.close()
    }
}
