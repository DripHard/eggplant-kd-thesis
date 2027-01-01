package com.example.eggplant_kdthesis

import android.graphics.BitmapFactory
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.util.Locale

@RunWith(AndroidJUnit4::class)
class BatchEvalTest {

    companion object {
        private const val TAG = "BatchEval"
        private const val TEST_IMAGES_ROOT = "test_images"
        private val IMAGE_EXTENSIONS = setOf("jpg", "jpeg", "png", "webp")
        private val MODELS = listOf(
            "mobilenetv2_kd_rgb_T4.0_a0.5_float32.tflite",
            "mobilenetv2_kd_rgb_T4.0_a0.5_int8.tflite"
        )
    }

    @Test
    fun evaluateFloat32AndInt8OnTestImages() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val testAssets = instrumentation.context.assets
        val appContext = instrumentation.targetContext

        val classDirs = testAssets.list(TEST_IMAGES_ROOT)
            ?.sorted()
            ?: emptyList()

        val samples = mutableListOf<Pair<String, String>>()
        for (className in classDirs) {
            val classPath = "$TEST_IMAGES_ROOT/$className"
            val files = testAssets.list(classPath)?.sorted() ?: continue
            for (fileName in files) {
                val ext = fileName.substringAfterLast('.', "").lowercase(Locale.US)
                if (ext in IMAGE_EXTENSIONS) {
                    samples.add(className to "$classPath/$fileName")
                }
            }
        }

        assertTrue(
            "No test images found under androidTest assets/$TEST_IMAGES_ROOT/<Class_Name>/",
            samples.isNotEmpty()
        )

        Log.i(TAG, "Discovered ${samples.size} test images across ${classDirs.size} classes.")

        for (modelAsset in MODELS) {
            var correct = 0
            var total = 0
            var totalLatencyMs = 0.0

            EggplantClassifier(appContext, modelAsset, numThreads = 4).use { classifier ->
                for ((trueLabel, assetPath) in samples) {
                    val bitmap = testAssets.open(assetPath).use { stream ->
                        BitmapFactory.decodeStream(stream)
                    }
                    if (bitmap == null) {
                        Log.w(TAG, "[$modelAsset] Failed to decode $assetPath; skipping.")
                        continue
                    }

                    val result = classifier.classify(bitmap)
                    bitmap.recycle()

                    val isCorrect = result.label == trueLabel
                    if (isCorrect) correct++
                    total++
                    totalLatencyMs += result.inferenceTimeMs

                    Log.d(
                        TAG,
                        String.format(
                            Locale.US,
                            "[%s] %s | true=%s pred=%s (%.1f%%) | %.2f ms | %s",
                            modelAsset,
                            assetPath,
                            trueLabel,
                            result.label,
                            result.confidence * 100f,
                            result.inferenceTimeMs,
                            if (isCorrect) "OK" else "MISS"
                        )
                    )
                }
            }

            val accuracyPct = if (total > 0) (correct * 100.0) / total else 0.0
            val avgLatencyMs = if (total > 0) totalLatencyMs / total else 0.0

            Log.i(
                TAG,
                String.format(
                    Locale.US,
                    "=== SUMMARY [%s] === Correct: %d/%d (%.2f%%) | Avg Latency: %.2f ms",
                    modelAsset,
                    correct,
                    total,
                    accuracyPct,
                    avgLatencyMs
                )
            )
        }
    }
}
