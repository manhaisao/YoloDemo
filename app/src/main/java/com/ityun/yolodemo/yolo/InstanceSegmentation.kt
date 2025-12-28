package com.ityun.yolodemo

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import com.ityun.yolodemo.MetaData.extractNamesFromLabelFile
import com.ityun.yolodemo.MetaData.extractNamesFromMetadata
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.FileUtil
import org.tensorflow.lite.support.common.ops.CastOp
import org.tensorflow.lite.support.common.ops.NormalizeOp
import org.tensorflow.lite.support.image.ImageProcessor
import org.tensorflow.lite.support.image.TensorImage
import org.tensorflow.lite.support.tensorbuffer.TensorBuffer
import java.nio.ByteBuffer

class InstanceSegmentation(
    context: Context,
    modelPath: String,
    labelPath: String?,
    private val instanceDetectionListener: InstanceDetectionListener,
    private val message: (String) -> Unit
) {
    private var interpreter: Interpreter
    private var labels = mutableListOf<String>()

    private var tensorWidth = 0
    private var tensorHeight = 0
    private var numChannel = 0
    private var numElements = 0


    // 图像进行归一化处理  然后将图像数据转换成FLOAT32
    private val imageProcessor = ImageProcessor.Builder()
        .add(NormalizeOp(INPUT_MEAN, INPUT_STANDARD_DEVIATION))
        .add(CastOp(INPUT_IMAGE_TYPE))
        .build()

    init {
        //初始化
        val options = Interpreter.Options()
        //设置 线程数 根据性能自行设置   还可以使用GPU加速 需要添加依赖
        options.numThreads = 4

        //加载模型
        val model = FileUtil.loadMappedFile(context, modelPath)
        interpreter = Interpreter(model, options)
        // 获取标签
        labels.addAll(extractNamesFromMetadata(model))
        if (labels.isEmpty()) {
            if (labelPath == null) {
                message("Model not contains metadata, provide LABELS_PATH in Constants.kt")
                labels.addAll(MetaData.TEMP_CLASSES)
            } else {
                labels.addAll(extractNamesFromLabelFile(context, labelPath))
            }
        }
        // 输入张量
        val inputShape = interpreter.getInputTensor(0)?.shape()
        // 输出张量
        val outputShape0 = interpreter.getOutputTensor(0)?.shape()

        // 获取输入输出张量的形状
        if (inputShape != null) {
            tensorWidth = inputShape[1]
            tensorHeight = inputShape[2]
            // If in case input shape is in format of [1, 3, ..., ...]
            if (inputShape[1] == 3) {
                tensorWidth = inputShape[2]
                tensorHeight = inputShape[3]
            }
        }

        // 获取输出张量的通道数和元素数
        if (outputShape0 != null) {
            numChannel = outputShape0[1]
            numElements = outputShape0[2]
        }
        Log.d("", "tensorWidth ${tensorWidth}    tensorHeight ${tensorHeight}  ")
        Log.d("", "numChannel ${numChannel}    numElements ${numElements}  ")
    }

    fun close() {
        interpreter.close()
    }

    fun invoke(frame: Bitmap) {
        if (tensorWidth == 0 || tensorHeight == 0 || numChannel == 0 || numElements == 0) {
            instanceDetectionListener.onError("Interpreter not initialized properly")
            return
        }

        // 预处理
        var preProcessTime = SystemClock.uptimeMillis()
        val imageBuffer = preProcess(frame)
        preProcessTime = SystemClock.uptimeMillis() - preProcessTime

        // 准备输出缓冲区（只保留边界框输出）
        val coordinatesBuffer = TensorBuffer.createFixedSize(
            intArrayOf(1, numChannel, numElements),
            OUTPUT_IMAGE_TYPE
        )
        val outputBuffer = mapOf<Int, Any>(0 to coordinatesBuffer.buffer.rewind())

        // 模型推理
        var interfaceTime = SystemClock.uptimeMillis()
        interpreter.runForMultipleInputsOutputs(imageBuffer, outputBuffer)
        interfaceTime = SystemClock.uptimeMillis() - interfaceTime

        // 后处理（只解析边界框）
        var postProcessTime = SystemClock.uptimeMillis()
        val bestBoxes = bestBox(coordinatesBuffer.floatArray) ?: run {
            instanceDetectionListener.onEmpty()
            return
        }
        postProcessTime = SystemClock.uptimeMillis() - postProcessTime

        // 回调结果
        instanceDetectionListener.onDetect(
            preProcessTime = preProcessTime,
            interfaceTime = interfaceTime,
            postProcessTime = postProcessTime,
            results = bestBoxes
        )
    }


    private fun bestBox(array: FloatArray): List<DetectionResult>? {
        val outputList = mutableListOf<DetectionResult>()

        for (c in 0 until numElements) {
            var maxConf = CONFIDENCE_THRESHOLD
            var maxIdx = -1
            var currentInd = 4 // 0-3是坐标(cx, cy, w, h)，从4开始是类别置信度
            var arrayIdx = c + numElements * currentInd

            // 找到最大置信度的类别
            while (currentInd < numChannel) { // 直接遍历到输出通道结束（无掩码权重）
                if (array[arrayIdx] > maxConf) {
                    maxConf = array[arrayIdx]
                    maxIdx = currentInd - 4 // 类别索引偏移
                }
                currentInd++
                arrayIdx += numElements
            }

            // 过滤低置信度结果
            if (maxConf > CONFIDENCE_THRESHOLD) {
                val cx = array[c] // 中心x（归一化）
                val cy = array[c + numElements] // 中心y（归一化）
                val w = array[c + numElements * 2] // 宽度
                val h = array[c + numElements * 3] // 高度

                // 计算边界框坐标
                val x1 = cx - (w / 2F).coerceIn(0F, 1F)
                val y1 = cy - (h / 2F).coerceIn(0F, 1F)
                val x2 = cx + (w / 2F).coerceIn(0F, 1F)
                val y2 = cy + (h / 2F).coerceIn(0F, 1F)

                outputList.add(
                    DetectionResult(
                        x1 = x1, y1 = y1, x2 = x2, y2 = y2,
                        confidence = maxConf,
                        className = labels[maxIdx],
                        classId = maxIdx
                    )
                )
            }
        }
        return if (outputList.isEmpty()) null else applyNMS(outputList)
    }

    // NMS实现（适配DetectionResult）
    private fun applyNMS(outputList: List<DetectionResult>): MutableList<DetectionResult> {
        val sortedBoxes = outputList.sortedByDescending { it.confidence }.toMutableList()
        val selectedBoxes = mutableListOf<DetectionResult>()

        while (sortedBoxes.isNotEmpty()) {
            val first = sortedBoxes.first()
            selectedBoxes.add(first)
            sortedBoxes.remove(first)

            val iterator = sortedBoxes.iterator()
            while (iterator.hasNext()) {
                val nextBox = iterator.next()
                if (calculateIoU(first, nextBox) >= IOU_THRESHOLD) {
                    iterator.remove()
                }
            }
        }
        return selectedBoxes
    }

    // IOU计算（适配DetectionResult）
    private fun calculateIoU(box1: DetectionResult, box2: DetectionResult): Float {
        val x1 = maxOf(box1.x1, box2.x1)
        val y1 = maxOf(box1.y1, box2.y1)
        val x2 = minOf(box1.x2, box2.x2)
        val y2 = minOf(box1.y2, box2.y2)
        val intersectionArea = maxOf(0F, x2 - x1) * maxOf(0F, y2 - y1)
        val box1Area = (box1.x2 - box1.x1) * (box1.y2 - box1.y1)
        val box2Area = (box2.x2 - box2.x1) * (box2.y2 - box2.y1)
        return intersectionArea / (box1Area + box2Area - intersectionArea)
    }

    private fun preProcess(frame: Bitmap): Array<ByteBuffer> {
        val resizedBitmap = Bitmap.createScaledBitmap(frame, tensorWidth, tensorHeight, false)
        val tensorImage = TensorImage(INPUT_IMAGE_TYPE)
        tensorImage.load(resizedBitmap)
        val processedImage = imageProcessor.process(tensorImage)
        return arrayOf(processedImage.buffer)
    }

    companion object {
        private const val INPUT_MEAN = 0f //均值，值为 0f
        private const val INPUT_STANDARD_DEVIATION = 255f   // 标准差，值为 255f
        private val INPUT_IMAGE_TYPE = DataType.FLOAT32 // 输入图像类型
        private val OUTPUT_IMAGE_TYPE = DataType.FLOAT32    // 输出图像类型
        private const val CONFIDENCE_THRESHOLD = 0.3F // 置信度阈值
        private const val IOU_THRESHOLD = 0.5F // IOU阈值
    }
}