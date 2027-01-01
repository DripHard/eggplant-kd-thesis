package com.example.eggplant_kdthesis

import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.example.eggplant_kdthesis.ui.theme.Eggplant_kdthesisTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Locale

private const val MODEL_FLOAT32 = "mobilenetv2_kd_rgb_T4.0_a0.5_float32.tflite"
private const val MODEL_INT8 = "mobilenetv2_kd_rgb_T4.0_a0.5_int8.tflite"

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            Eggplant_kdthesisTheme {
                EggplantClassifierScreen()
            }
        }
    }
}

private fun decodeBitmapFromUri(context: Context, uri: Uri): Bitmap {
    return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
        val source = ImageDecoder.createSource(context.contentResolver, uri)
        ImageDecoder.decodeBitmap(source) { decoder, _, _ ->
            decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
        }
    } else {
        @Suppress("DEPRECATION")
        MediaStore.Images.Media.getBitmap(context.contentResolver, uri)
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun EggplantClassifierScreen() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    var useInt8 by remember { mutableStateOf(true) }
    var selectedBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var result by remember { mutableStateOf<ClassificationResult?>(null) }
    var benchmark by remember { mutableStateOf<BenchmarkSummary?>(null) }
    var isBusy by remember { mutableStateOf(false) }
    var errorMessage by remember { mutableStateOf<String?>(null) }

    val activeModelName = if (useInt8) MODEL_INT8 else MODEL_FLOAT32

    val classifier = remember(activeModelName) {
        try {
            errorMessage = null
            EggplantClassifier(context = context, modelAssetName = activeModelName)
        } catch (e: Exception) {
            errorMessage = "Failed to load $activeModelName: ${e.localizedMessage ?: e.javaClass.simpleName}"
            null
        }
    }

    DisposableEffect(classifier) {
        onDispose {
            classifier?.close()
        }
    }

    LaunchedEffect(selectedBitmap, classifier) {
        val bmp = selectedBitmap
        val clf = classifier
        if (bmp != null && clf != null) {
            isBusy = true
            benchmark = null
            errorMessage = null
            try {
                result = withContext(Dispatchers.Default) {
                    clf.classify(bmp)
                }
            } catch (e: Exception) {
                errorMessage = "Inference error: ${e.localizedMessage ?: e.javaClass.simpleName}"
            } finally {
                isBusy = false
            }
        }
    }

    val galleryLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.GetContent()
    ) { uri: Uri? ->
        if (uri != null) {
            try {
                selectedBitmap = decodeBitmapFromUri(context, uri)
            } catch (e: Exception) {
                errorMessage = "Could not load image: ${e.localizedMessage ?: e.javaClass.simpleName}"
            }
        }
    }

    val cameraLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.TakePicturePreview()
    ) { bmp: Bitmap? ->
        if (bmp != null) {
            selectedBitmap = bmp
        }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("Eggplant Disease Classifier") }
            )
        }
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
                .padding(horizontal = 16.dp, vertical = 12.dp)
                .verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            // Model precision toggle card
            Card(
                modifier = Modifier.fillMaxWidth(),
                colors = CardDefaults.cardColors(
                    containerColor = MaterialTheme.colorScheme.surfaceVariant
                )
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 16.dp, vertical = 12.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = if (useInt8) "Model: INT8 Quantized" else "Model: Float32",
                            style = MaterialTheme.typography.titleSmall,
                            fontWeight = FontWeight.SemiBold
                        )
                        Text(
                            text = activeModelName,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Text("FP32", style = MaterialTheme.typography.labelMedium)
                        Switch(
                            checked = useInt8,
                            onCheckedChange = { useInt8 = it },
                            enabled = !isBusy
                        )
                        Text("INT8", style = MaterialTheme.typography.labelMedium)
                    }
                }
            }

            // Image selection buttons
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                Button(
                    onClick = { galleryLauncher.launch("image/*") },
                    enabled = !isBusy,
                    modifier = Modifier.weight(1f)
                ) {
                    Text("Pick from Gallery")
                }
                OutlinedButton(
                    onClick = { cameraLauncher.launch(null) },
                    enabled = !isBusy,
                    modifier = Modifier.weight(1f)
                ) {
                    Text("Take Photo")
                }
            }

            // Image preview
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(240.dp)
                    .clip(RoundedCornerShape(12.dp))
                    .background(MaterialTheme.colorScheme.surfaceVariant),
                contentAlignment = Alignment.Center
            ) {
                val bmp = selectedBitmap
                if (bmp != null) {
                    Image(
                        bitmap = bmp.asImageBitmap(),
                        contentDescription = "Selected eggplant leaf",
                        modifier = Modifier.fillMaxSize(),
                        contentScale = ContentScale.Crop
                    )
                } else {
                    Text(
                        text = "Select or capture a leaf image",
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
                if (isBusy) {
                    CircularProgressIndicator()
                }
            }

            // Error banner
            errorMessage?.let { msg ->
                Card(
                    modifier = Modifier.fillMaxWidth(),
                    colors = CardDefaults.cardColors(
                        containerColor = MaterialTheme.colorScheme.errorContainer
                    )
                ) {
                    Text(
                        text = msg,
                        modifier = Modifier.padding(12.dp),
                        color = MaterialTheme.colorScheme.onErrorContainer,
                        style = MaterialTheme.typography.bodySmall
                    )
                }
            }

            // Prediction & Top-3 Scores
            result?.let { res ->
                Card(modifier = Modifier.fillMaxWidth()) {
                    Column(
                        modifier = Modifier.padding(16.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Text(
                            text = "Top Prediction",
                            style = MaterialTheme.typography.labelLarge,
                            color = MaterialTheme.colorScheme.primary
                        )
                        Text(
                            text = res.label.replace('_', ' '),
                            style = MaterialTheme.typography.headlineSmall,
                            fontWeight = FontWeight.Bold
                        )
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween
                        ) {
                            Text(
                                text = String.format(
                                    Locale.US,
                                    "Confidence: %.1f%%",
                                    res.confidence * 100f
                                ),
                                style = MaterialTheme.typography.bodyMedium,
                                fontWeight = FontWeight.Medium
                            )
                            Text(
                                text = String.format(
                                    Locale.US,
                                    "Inference: %.2f ms",
                                    res.inferenceTimeMs
                                ),
                                style = MaterialTheme.typography.bodyMedium
                            )
                        }

                        HorizontalDivider(modifier = Modifier.padding(vertical = 4.dp))

                        Text(
                            text = "Top-3 Scores",
                            style = MaterialTheme.typography.titleSmall,
                            fontWeight = FontWeight.SemiBold
                        )
                        res.allScores.take(3).forEach { (label, score) ->
                            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.SpaceBetween
                                ) {
                                    Text(
                                        text = label.replace('_', ' '),
                                        style = MaterialTheme.typography.bodySmall
                                    )
                                    Text(
                                        text = String.format(Locale.US, "%.1f%%", score * 100f),
                                        style = MaterialTheme.typography.bodySmall,
                                        fontWeight = FontWeight.Medium
                                    )
                                }
                                LinearProgressIndicator(
                                    progress = { score.coerceIn(0f, 1f) },
                                    modifier = Modifier.fillMaxWidth()
                                )
                            }
                        }
                    }
                }
            }

            // 50x Latency Benchmark Button
            Button(
                onClick = {
                    val bmp = selectedBitmap
                    val clf = classifier
                    if (bmp != null && clf != null && !isBusy) {
                        scope.launch {
                            isBusy = true
                            errorMessage = null
                            try {
                                benchmark = withContext(Dispatchers.Default) {
                                    clf.benchmark(bmp, warmupRuns = 5, timedRuns = 50)
                                }
                            } catch (e: Exception) {
                                errorMessage = "Benchmark error: ${e.localizedMessage ?: e.javaClass.simpleName}"
                            } finally {
                                isBusy = false
                            }
                        }
                    }
                },
                enabled = selectedBitmap != null && classifier != null && !isBusy,
                modifier = Modifier.fillMaxWidth()
            ) {
                Text("Run 50x Latency Benchmark")
            }

            // Benchmark Summary Card
            benchmark?.let { bm ->
                Card(
                    modifier = Modifier.fillMaxWidth(),
                    colors = CardDefaults.cardColors(
                        containerColor = MaterialTheme.colorScheme.secondaryContainer
                    )
                ) {
                    Column(
                        modifier = Modifier.padding(16.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        Text(
                            text = "Latency Benchmark (${bm.warmupRuns} warm-up + ${bm.timedRuns} timed)",
                            style = MaterialTheme.typography.titleSmall,
                            fontWeight = FontWeight.SemiBold,
                            color = MaterialTheme.colorScheme.onSecondaryContainer
                        )
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween
                        ) {
                            Text(
                                text = String.format(Locale.US, "Mean: %.2f ms", bm.meanMs),
                                style = MaterialTheme.typography.bodyMedium
                            )
                            Text(
                                text = String.format(Locale.US, "Median: %.2f ms", bm.medianMs),
                                style = MaterialTheme.typography.bodyMedium
                            )
                        }
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween
                        ) {
                            Text(
                                text = String.format(Locale.US, "Min: %.2f ms", bm.minMs),
                                style = MaterialTheme.typography.bodyMedium
                            )
                            Text(
                                text = String.format(Locale.US, "Max: %.2f ms", bm.maxMs),
                                style = MaterialTheme.typography.bodyMedium
                            )
                        }
                    }
                }
            }

            Spacer(modifier = Modifier.height(8.dp))
        }
    }
}
