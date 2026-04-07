#include "Detector.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/dnn.hpp>
#include <stdexcept>
#include <algorithm>
#include <numeric>

// COCO class names (80 classes).
const std::vector<std::string> Detector::COCO_CLASSES = {
    "person","bicycle","car","motorbike","aeroplane","bus","train","truck",
    "boat","traffic light","fire hydrant","stop sign","parking meter","bench",
    "bird","cat","dog","horse","sheep","cow","elephant","bear","zebra","giraffe",
    "backpack","umbrella","handbag","tie","suitcase","frisbee","skis","snowboard",
    "sports ball","kite","baseball bat","baseball glove","skateboard","surfboard",
    "tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl",
    "banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza",
    "donut","cake","chair","sofa","pottedplant","bed","diningtable","toilet",
    "tvmonitor","laptop","mouse","remote","keyboard","cell phone","microwave",
    "oven","toaster","sink","refrigerator","book","clock","vase","scissors",
    "teddy bear","hair drier","toothbrush"
};

Detector::Detector(const std::string& modelPath, float nmsThreshold, float confThreshold)
    : env_(ORT_LOGGING_LEVEL_WARNING, "mot_detector")
    , session_(env_, modelPath.c_str(), sessionOptions_)
    , nmsThresh_(nmsThreshold)
    , confThresh_(confThreshold)
{
    sessionOptions_.SetIntraOpNumThreads(1);
    sessionOptions_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
}

std::vector<Detection> Detector::detect(const cv::Mat& frame) {
    if (frame.empty()) return {};

    float scaleX = static_cast<float>(frame.cols) / INPUT_W;
    float scaleY = static_cast<float>(frame.rows) / INPUT_H;

    // Preprocess: resize + normalize to [0,1] NCHW tensor.
    auto inputTensor = preprocess(frame, INPUT_W, INPUT_H);

    // Run ONNX inference.
    std::array<int64_t, 4> inputShape = {1, 3, INPUT_H, INPUT_W};
    auto memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value inputOrtTensor = Ort::Value::CreateTensor<float>(
        memInfo, inputTensor.data(), inputTensor.size(),
        inputShape.data(), inputShape.size()
    );

    const char* inputNames[]  = {"images"};
    const char* outputNames[] = {"output0"};

    auto outputTensors = session_.Run(
        Ort::RunOptions{nullptr},
        inputNames,  &inputOrtTensor, 1,
        outputNames, 1
    );

    // Decode output tensor.
    auto* rawData = outputTensors[0].GetTensorData<float>();
    auto  shape   = outputTensors[0].GetTensorTypeAndShapeInfo().GetShape();

    // YOLOv8 output: [1, 84, 8400]
    // 84 = 4 box coords + 80 class scores
    int numBoxes   = static_cast<int>(shape[2]);
    int numClasses = static_cast<int>(shape[1]) - 4;

    auto detections = decodeOutput(rawData, numBoxes, numClasses, scaleX, scaleY);
    return applyNMS(detections);
}

std::vector<float> Detector::preprocess(const cv::Mat& frame, int targetW, int targetH) {
    cv::Mat resized;
    cv::resize(frame, resized, cv::Size(targetW, targetH));

    cv::Mat floatImg;
    resized.convertTo(floatImg, CV_32FC3, 1.0f / 255.0f);

    // Convert HWC to CHW (NCHW tensor layout).
    std::vector<float> tensor(3 * targetH * targetW);
    for (int c = 0; c < 3; c++)
        for (int h = 0; h < targetH; h++)
            for (int w = 0; w < targetW; w++)
                tensor[c * targetH * targetW + h * targetW + w] =
                    floatImg.at<cv::Vec3f>(h, w)[c];

    return tensor;
}

std::vector<Detection> Detector::decodeOutput(
    const float* data, int numBoxes, int numClasses,
    float scaleX, float scaleY)
{
    std::vector<Detection> detections;

    for (int i = 0; i < numBoxes; i++) {
        // Box coords are at rows 0-3, class scores at rows 4-83.
        float cx = data[0 * numBoxes + i];
        float cy = data[1 * numBoxes + i];
        float w  = data[2 * numBoxes + i];
        float h  = data[3 * numBoxes + i];

        // Find best class.
        int   bestClass = 0;
        float bestScore = 0.0f;
        for (int c = 0; c < numClasses; c++) {
            float score = data[(4 + c) * numBoxes + i];
            if (score > bestScore) { bestScore = score; bestClass = c; }
        }

        if (bestScore < confThresh_) continue;

        // Scale box back to original frame dimensions.
        float x1 = (cx - w / 2.0f) * scaleX;
        float y1 = (cy - h / 2.0f) * scaleY;

        Detection det;
        det.box     = cv::Rect2f(x1, y1, w * scaleX, h * scaleY);
        det.conf    = bestScore;
        det.classId = bestClass;
        det.label   = (bestClass < static_cast<int>(COCO_CLASSES.size()))
                      ? COCO_CLASSES[bestClass] : "unknown";
        detections.push_back(det);
    }

    return detections;
}

std::vector<Detection> Detector::applyNMS(std::vector<Detection>& dets) {
    if (dets.empty()) return {};

    // Sort by confidence descending.
    std::sort(dets.begin(), dets.end(),
        [](const Detection& a, const Detection& b) { return a.conf > b.conf; });

    std::vector<bool> suppressed(dets.size(), false);
    std::vector<Detection> result;

    for (int i = 0; i < static_cast<int>(dets.size()); i++) {
        if (suppressed[i]) continue;
        result.push_back(dets[i]);
        for (int j = i + 1; j < static_cast<int>(dets.size()); j++) {
            if (!suppressed[j] && computeIoU(dets[i].box, dets[j].box) > nmsThresh_)
                suppressed[j] = true;
        }
    }

    return result;
}
