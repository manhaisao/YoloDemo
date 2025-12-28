package com.ityun.yolodemo

// 简化的检测结果数据类
data class DetectionResult(
    val x1: Float, val y1: Float, // 左上角坐标（归一化）
    val x2: Float, val y2: Float, // 右下角坐标（归一化）
    val confidence: Float,        // 置信度
    val className: String,        // 类别名称
    val classId: Int              // 类别ID
)