#pragma once
#include <opencv2/core.hpp>
#include <vector>
#include <string>

// A single detection output from the YOLO model for one frame.
struct Detection {
    cv::Rect2f box;       // bounding box in pixel coordinates
    float       conf;     // confidence score [0, 1]
    int         classId;  // class index from the model
    std::string label;    // human-readable class name
};

// Convenience: compute Intersection over Union between two boxes.
// Returns a value in [0, 1]. Zero means no overlap.
float computeIoU(const cv::Rect2f& a, const cv::Rect2f& b);
