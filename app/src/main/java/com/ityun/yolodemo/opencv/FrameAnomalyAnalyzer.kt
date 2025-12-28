import android.graphics.ImageFormat
import android.media.Image
import android.util.Log
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import org.opencv.video.BackgroundSubtractor
import org.opencv.video.Video

class FrameAnomalyAnalyzer(
    private var diffThreshold: Int,
    // 1. 前景占比阈值改为 Float 以支持小数百分比
    private var fgRatioThreshold: Float,
    private var mog2History: Int,
    private var mog2VarThreshold: Int,
    private val anomalyCallback: AnomalyCallback
) : ImageAnalysis.Analyzer {

    private val TAG = "FrameAnomalyAnalyzer"

    // OpenCV 资源
    private val prevFrame = Mat()
    private val yuvMat = Mat()
    private val grayMat = Mat()
    private val diffMat = Mat()
    private val binaryMat = Mat()
    private val fgMaskMat = Mat()
    private var mog2BgSubtractor: BackgroundSubtractor? = null

    // 抽帧配置
    private val frameAnalysisInterval = 400L
    private var lastAnalysisTime = 0L

    // 2. 连续异常检测计数（解决单次漏检）
    private var consecutiveAnomalyCount = 0
    private val consecutiveThreshold = 1  // 连续1帧即判定

    // 3. 背景稳定状态标记（动态调整敏感度）
    private var isBackgroundStable = false
    private val stableFrameCount = 300  // 300帧后认为背景稳定
    private var frameCount = 0

    interface AnomalyCallback {
        fun onAnomalyDetected(isAnomaly: Boolean, fgRatio: Float)
    }

    init {
        initOpenCVResources()
    }

    /**
     * 初始化OpenCV资源：创建MOG2实例
     */
    private fun initOpenCVResources() {
        createMog2Subtractor(1000, 80)
    }

    /**
     * 单独封装MOG2实例创建方法，便于动态更新参数
     */
    private fun createMog2Subtractor(history: Int, varThreshold: Int) {
        mog2BgSubtractor = Video.createBackgroundSubtractorMOG2(
            history, //指定背景模型所使用的历史帧数量
            varThreshold.toDouble(),//判断像素是否属于前景的方差阈值
            true  // 控制算法是否检测并标记阴影区域。
        )
    }

    /**
     * 更新灵敏度参数：通过重建实例实现参数更新
     */
    fun updateSensitivityParams(
        newDiffThreshold: Int,
        newFgRatioThreshold: Float,
        newMog2History: Int,
        newMog2VarThreshold: Int
    ) {
        diffThreshold = newDiffThreshold
        fgRatioThreshold = newFgRatioThreshold
        mog2History = newMog2History
        mog2VarThreshold = newMog2VarThreshold

        // 重新创建MOG2实例应用新参数
        createMog2Subtractor(newMog2History, newMog2VarThreshold)
    }

    /**
     * 帧分析核心方法：动态调整参数改为重建实例
     */
    override fun analyze(imageProxy: ImageProxy) {
        val currentTime = System.currentTimeMillis()
        if (currentTime - lastAnalysisTime < frameAnalysisInterval) {
            imageProxy.close()
            return
        }
        lastAnalysisTime = currentTime

        val image = imageProxy.image ?: run {
            imageProxy.close()
            return
        }

        if (image.format != ImageFormat.YUV_420_888) {
            imageProxy.close()
            return
        }

        try {
            yuvToMat(image, yuvMat)
            Imgproc.cvtColor(yuvMat, grayMat, Imgproc.COLOR_YUV2GRAY_420)
            Imgproc.GaussianBlur(grayMat, grayMat, Size(3.0, 3.0), 0.0)

            val fgRatio = detectAnomalyByMOG2(grayMat)
//            val fgRatio = detectAnomalyByFrameDiff(grayMat)
            // 6. 优化异常判断逻辑
            val isAnomalyFrame = fgRatio >= fgRatioThreshold
            val fastAnomalyRatio = fgRatioThreshold * 2  // 快速异常阈值

            if (isAnomalyFrame) {
                consecutiveAnomalyCount++
                val finalAnomaly = consecutiveAnomalyCount >= consecutiveThreshold || fgRatio >= fastAnomalyRatio
                anomalyCallback.onAnomalyDetected(finalAnomaly, fgRatio)
            } else {
                consecutiveAnomalyCount = 0
                anomalyCallback.onAnomalyDetected(false, fgRatio)
            }

        } catch (e: Exception) {
            Log.e(TAG, "帧分析失败：${e.message}")
        } finally {
            imageProxy.close()
        }
    }

    /**
     * MOG2背景减法检测：优化阴影过滤
     */
    private fun detectAnomalyByMOG2(grayFrame: Mat): Float {
        mog2BgSubtractor?.apply(grayFrame, fgMaskMat) ?: return 0f

        // 7. 精细化阴影过滤（只保留纯前景255，排除阴影127）
        Core.inRange(fgMaskMat, Scalar(255.0), Scalar(255.0), binaryMat)

        // 8. 轻量级形态学处理（去除噪点）
        val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(2.0, 2.0))
        Imgproc.erode(binaryMat, binaryMat, kernel)

        // 计算前景占比
        val fgPixelCount = Core.countNonZero(binaryMat)
        val totalPixels = binaryMat.rows() * binaryMat.cols()
        return (fgPixelCount.toFloat() / totalPixels) * 100
    }

    /**
     * 帧间差分法（保持不变）
     */
    private fun detectAnomalyByFrameDiff(grayFrame: Mat): Float {
        if (prevFrame.empty()) {
            grayFrame.copyTo(prevFrame)
            return 0f
        }

        Core.absdiff(prevFrame, grayFrame, diffMat)
        Imgproc.threshold(diffMat, binaryMat, diffThreshold.toDouble(), 255.0, Imgproc.THRESH_BINARY)

        val fgPixelCount = Core.countNonZero(binaryMat)
        val totalPixels = binaryMat.rows() * binaryMat.cols()
        val fgRatio = (fgPixelCount.toFloat() / totalPixels) * 100

        grayFrame.copyTo(prevFrame)
        return fgRatio
    }

    /**
     * YUV转Mat（保持不变）
     */
    private fun yuvToMat(image: Image, mat: Mat) {
        val planes = image.planes
        val yPlane = planes[0]
        val uPlane = planes[1]
        val vPlane = planes[2]

        val width = image.width
        val height = image.height

        if (mat.empty() || mat.rows() != height || mat.cols() != width) {
            mat.create(height + height / 2, width, CvType.CV_8UC1)
        }

        val yBuffer = ByteArray(yPlane.buffer.remaining())
        yPlane.buffer.get(yBuffer)
        val uBuffer = ByteArray(uPlane.buffer.remaining())
        uPlane.buffer.get(uBuffer)
        val vBuffer = ByteArray(vPlane.buffer.remaining())
        vPlane.buffer.get(vBuffer)

        mat.put(0, 0, yBuffer)
        mat.put(height, 0, uBuffer)
        mat.put(height + height / 4, 0, vBuffer)
    }

    /**
     * 释放资源（保持不变）
     */
    fun releaseResources() {
        if (!prevFrame.empty()) prevFrame.release()
        if (!yuvMat.empty()) yuvMat.release()
        if (!grayMat.empty()) grayMat.release()
        if (!diffMat.empty()) diffMat.release()
        if (!binaryMat.empty()) binaryMat.release()
        if (!fgMaskMat.empty()) fgMaskMat.release()
        mog2BgSubtractor = null
    }
}