package com.ityun.yolodemo

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import androidx.core.content.ContextCompat


class DrawImages(private val context: Context) {

    // 边界框颜色列表
    private val boxColors = listOf(
        R.color.overlay_orange,
        R.color.overlay_blue,
        R.color.overlay_green,
        R.color.overlay_red,
        R.color.overlay_pink,
        R.color.overlay_cyan,
        R.color.overlay_purple,
        R.color.overlay_gray,
        R.color.overlay_teal,
        R.color.overlay_yellow,
    )

    /**
     * 绘制检测结果
     * @param results 检测结果列表
     * @param targetWidth 目标画布宽度（如需固定尺寸可指定，如不指定则自动计算）
     * @param targetHeight 目标画布高度（如需固定尺寸可指定，如不指定则自动计算）
     */
    fun invoke(
        results: List<DetectionResult>,
        targetWidth: Int? = null,
        targetHeight: Int? = null
    ): Bitmap {
        if (results.isEmpty()) {
            return Bitmap.createBitmap(100, 100, Bitmap.Config.ARGB_8888)
        }

        // 确定最终画布尺寸
        val (canvasWidth, canvasHeight) = if (targetWidth != null && targetHeight != null) {
            // 使用指定的目标尺寸
            Pair(targetWidth, targetHeight)
        } else {
            // 默认使用1000x1000的画布
            Pair(1000, 1000)
        }

        // 创建画布
        val combined = Bitmap.createBitmap(canvasWidth, canvasHeight, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(combined)

        // 绘制所有检测结果
        results.forEach { result ->
            val colorResId = boxColors[result.classId % boxColors.size]
            drawSingleDetection(
                canvas = canvas,
                result = result,
                canvasWidth = canvasWidth,
                canvasHeight = canvasHeight,
                colorResId = colorResId
            )
        }

        return combined
    }

    /**
     * 绘制单个检测结果
     */
    private fun drawSingleDetection(
        canvas: Canvas,
        result: DetectionResult,
        canvasWidth: Int,
        canvasHeight: Int,
        colorResId: Int
    ) {
        val boxColor = ContextCompat.getColor(context, colorResId)

        // 直接将归一化坐标转换为画布上的像素坐标
        val left = (result.x1 * canvasWidth).toInt()
        val top = (result.y1 * canvasHeight).toInt()
        val right = (result.x2 * canvasWidth).toInt()
        val bottom = (result.y2 * canvasHeight).toInt()

        // 绘制边界框
        val boxPaint = Paint().apply {
            color = boxColor
            strokeWidth = 3F
            style = Paint.Style.STROKE
            isAntiAlias = true // 抗锯齿，使线条更平滑
        }
        canvas.drawRect(left.toFloat(), top.toFloat(), right.toFloat(), bottom.toFloat(), boxPaint)

        // 2. 绘制标签（类别+置信度）
        val label = "${result.className} ${String.format("%.2f", result.confidence)}"

        // 文本画笔
        val textPaint = Paint().apply {
            color = Color.WHITE
            textSize = 24f
            isAntiAlias = true
            style = Paint.Style.FILL
        }

        // 计算文本尺寸
        val textBounds = android.graphics.Rect()
        textPaint.getTextBounds(label, 0, label.length, textBounds)

        // 文本背景画笔
        val backgroundPaint = Paint().apply {
            color = boxColor
            style = Paint.Style.FILL
        }

        // 绘制文本背景
        val padding = 8
        canvas.drawRect(
            left.toFloat(),
            (top - textBounds.height() - padding * 2).toFloat(),
            (left + textBounds.width() + padding * 2).toFloat(),
            top.toFloat(),
            backgroundPaint
        )

        // 绘制文本
        canvas.drawText(
            label,
            (left + padding).toFloat(),
            (top - padding).toFloat(),
            textPaint
        )
    }
}
