package com.ityun.yolodemo

import FrameAnomalyAnalyzer
import android.Manifest
import android.content.ContentValues
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.os.Bundle
import android.provider.MediaStore
import android.util.Log
import android.widget.SeekBar
import android.widget.Toast
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.lifecycle.lifecycleScope
import com.ityun.yolodemo.databinding.ActivityMainBinding
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import androidx.core.graphics.createBitmap
import org.opencv.android.OpenCVLoader

class MainActivity : AppCompatActivity(), FrameAnomalyAnalyzer.AnomalyCallback {

    private lateinit var binding: ActivityMainBinding

    private lateinit var previewView: PreviewView
    private lateinit var camera: Camera
    private var segmentedBitmap: Bitmap? = null
    private var originalBitmap: Bitmap? = null
    private lateinit var cameraExecutor: ExecutorService

    private var diffThreshold = 25 // 帧间差分阈值
    private var fgRatioThreshold = 5f // 前景占比阈值（%）
    private var mog2History = 1000 // MOG2 历史帧数
    private var mog2VarThreshold = 80// MOG2 方差阈值
    private lateinit var anomalyAnalyzer: FrameAnomalyAnalyzer
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContentView(R.layout.activity_main)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)
        ViewCompat.setOnApplyWindowInsetsListener(findViewById(R.id.main)) { v, insets ->
            val systemBars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            v.setPadding(systemBars.left, systemBars.top, systemBars.right, systemBars.bottom)
            insets
        }

        // 初始化 OpenCV
        initOpenCV()

        // 初始化异常分析器
        anomalyAnalyzer = FrameAnomalyAnalyzer(
            diffThreshold,
            fgRatioThreshold,
            mog2History,
            mog2VarThreshold,
            this
        )

        previewView = binding.previewView
        checkPermission()

    }

    /**
     * 初始化 OpenCV
     */
    private fun initOpenCV() {
        if (!OpenCVLoader.initDebug()) {
            Toast.makeText(this, "OpenCV 初始化失败", Toast.LENGTH_SHORT).show()
            finish()
        } else {
            Log.d("CameraX", "OpenCV 初始化成功（远程依赖版）")
        }
    }


    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)

        cameraProviderFuture.addListener({
            val cameraProvider: ProcessCameraProvider = cameraProviderFuture.get()
            val aspectRatio = AspectRatio.RATIO_4_3
            val preview = Preview.Builder()
                .setTargetAspectRatio(aspectRatio)
                .build().also {
                    it.setSurfaceProvider(previewView.surfaceProvider) // 使用 setSurfaceProvider 方法
                }
            val imageAnalyzer = ImageAnalysis.Builder()
                .setTargetAspectRatio(aspectRatio)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
                .build().also {
                    it.setAnalyzer(Executors.newSingleThreadExecutor(), ImageAnalyzer())
                }

            val cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA

            try {
                cameraProvider.unbindAll()
                camera =
                    cameraProvider.bindToLifecycle(this, cameraSelector, preview, imageAnalyzer)
                setupZoomSlider()
            } catch (exc: Exception) {
                Log.e("CameraX", "Use case binding failed", exc)
            }
        }, ContextCompat.getMainExecutor(this))
    }

    /**
     * Sets up the zoom slider (SeekBar) to control the camera zoom.
     * The slider is set to start with its minimum value.
     */
    private fun setupZoomSlider() {
        val seekBar = binding.zoomSeekBar
        seekBar.progress = 0
        seekBar.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar, progress: Int, fromUser: Boolean) {
                val zoomState = camera.cameraInfo.zoomState.value ?: return
                val minZoom = zoomState.minZoomRatio    // Typically 1.0
                val maxZoom = zoomState.maxZoomRatio

                val newZoomRatio =
                    minZoom + (progress.toFloat() / seekBar.max) * (maxZoom - minZoom)
                camera.cameraControl.setZoomRatio(newZoomRatio)
                Log.d("CameraZoom", "Updated zoom ratio: $newZoomRatio")
            }

            override fun onStartTrackingTouch(seekBar: SeekBar) {
            }

            override fun onStopTrackingTouch(seekBar: SeekBar) {
            }
        })

        val currentProgress = seekBar.progress
        val zoomState = camera.cameraInfo.zoomState.value
        if (zoomState != null) {
            val minZoom = zoomState.minZoomRatio
            val maxZoom = zoomState.maxZoomRatio
            val newZoomRatio =
                minZoom + (currentProgress.toFloat() / seekBar.max) * (maxZoom - minZoom)
            camera.cameraControl.setZoomRatio(newZoomRatio)
            Log.d("CameraZoom", "Initialized zoom ratio: $newZoomRatio")
        }
    }

    private fun saveCombinedImage() {
        val original = originalBitmap ?: run {
            Log.e("CameraX", "No original bitmap available!")
            Toast.makeText(this, "No original frame to save.", Toast.LENGTH_SHORT).show()
            return
        }

        val segmented = segmentedBitmap ?: run {
            Log.e("CameraX", "No segmented bitmap available!")
            Toast.makeText(this, "No segmentation result to save.", Toast.LENGTH_SHORT).show()
            return
        }

        try {
            val combinedBitmap =
                createBitmap(original.width, original.height)
            val canvas = Canvas(combinedBitmap)
            canvas.drawBitmap(original, 0f, 0f, null)
            canvas.drawBitmap(segmented, 0f, 0f, null)
            val photoDirectory = File("/storage/emulated/0/Download").apply { mkdirs() }
            val timestamp = System.currentTimeMillis()
            val photoFile = File(photoDirectory, "combined_image_$timestamp.jpg")
            FileOutputStream(photoFile).use { out ->
                combinedBitmap.compress(Bitmap.CompressFormat.JPEG, 100, out)
                out.flush()
            }
            addImageToGallery(photoFile)
            Toast.makeText(
                this@MainActivity,
                "Combined Image Saved: ${photoFile.absolutePath}",
                Toast.LENGTH_SHORT
            ).show()
            Log.d("CameraX", "Combined Image saved successfully.")
        } catch (e: Exception) {
            Log.e("CameraX", "Error saving combined image: ${e.message}", e)
        }
    }

    private fun addImageToGallery(file: File) {
        try {
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, file.name)
                put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                put(MediaStore.Images.Media.DATA, file.absolutePath)
            }
            contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            Log.d("CameraX", "Image added to gallery: ${file.absolutePath}")
        } catch (e: Exception) {
            Log.e("CameraX", "Error adding image to gallery: ${e.message}", e)
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
    }

    private fun checkPermission() = lifecycleScope.launch(Dispatchers.IO) {
        val isGranted = REQUIRED_PERMISSIONS.all {
            ActivityCompat.checkSelfPermission(baseContext, it) == PackageManager.PERMISSION_GRANTED
        }
        if (isGranted) {
            startCamera()
        } else {
            requestPermissionLauncher.launch(REQUIRED_PERMISSIONS)
        }
    }

    private val requestPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { map ->
        if (map.all { it.value }) {
            startCamera()
        } else {
            Toast.makeText(baseContext, "Permission required", Toast.LENGTH_LONG).show()
        }
    }

    companion object {
        val REQUIRED_PERMISSIONS = mutableListOf(
            Manifest.permission.CAMERA
        ).toTypedArray()
    }

    inner class ImageAnalyzer : ImageAnalysis.Analyzer {
        override fun analyze(imageProxy: ImageProxy) {
            anomalyAnalyzer.analyze(imageProxy)

        }
    }


    override fun onAnomalyDetected(isAnomaly: Boolean, fgRatio: Float) {
        runOnUiThread {
            Log.d("FrameAnomalyAnalyzer", "isAnomaly:${isAnomaly}  fgRatio:${fgRatio} ")
            binding.tvIsAnomaly.text = if (isAnomaly) "画面异常" else "正常画面"
            binding.tvFgRatio.text = fgRatio.toString()
        }
    }
}