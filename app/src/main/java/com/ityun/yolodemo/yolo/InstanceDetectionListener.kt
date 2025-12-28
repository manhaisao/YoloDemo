package com.ityun.yolodemo

import com.ityun.yolodemo.DetectionResult

interface InstanceDetectionListener {
    fun onError(error: String)
    fun onEmpty()
    fun onDetect(
        preProcessTime: Long,
        interfaceTime: Long,
        postProcessTime: Long,
        results: List<DetectionResult> // 只返回检测框结果
    )
}