#pragma once
#include "Detection.h"
#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

// Wraps ONNX Runtime inference for a YOLOv8 model.
//
// Usage:
//   Detector detector("models/yolov8n.onnx", 0.45f, 0.5f);
//   auto detections = detector.detect(frame);
//
// The model must be exported from Ultralytics in ONNX format:
//   from ultralytics import YOLO
//   YOLO("yolov8n.pt").export(format="onnx", imgsz=640)
class Detector {
public:
    Detector(const std::string& modelPath,
             float nmsThreshold  = 0.45f,
             float confThreshold = 0.50f);

    // Run inference on a single frame.
    // Returns all detections that pass confidence and NMS thresholds.
    std::vector<Detection> detect(const cv::Mat& frame);

private:
    // Resize + normalize frame into a 1x3x640x640 NCHW tensor.
    std::vector<float> preprocess(const cv::Mat& frame,
                                  int targetW, int targetH);

    // Decode raw ONNX output tensor into Detection structs.
    // Raw output shape: [1, 84, 8400] for COCO-trained YOLOv8.
    std::vector<Detection> decodeOutput(const float* data,
                                        int numBoxes,
                                        int numClasses,
                                        float scaleX,
                                        float scaleY);

    // Apply Non-Maximum Suppression to remove duplicate boxes.
    std::vector<Detection> applyNMS(std::vector<Detection>& detections);

    Ort::Env            env_;
    Ort::Session        session_;
    Ort::SessionOptions sessionOptions_;

    float nmsThresh_;
    float confThresh_;

    // Input dimensions expected by the model.
    static constexpr int INPUT_W = 640;
    static constexpr int INPUT_H = 640;

    // COCO class names — 80 classes.
    static const std::vector<std::string> COCO_CLASSES;
};
