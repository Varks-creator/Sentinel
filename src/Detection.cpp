#include "Detection.h"
#include <algorithm>

float computeIoU(const cv::Rect2f& a, const cv::Rect2f& b) {
    float interX1 = std::max(a.x, b.x);
    float interY1 = std::max(a.y, b.y);
    float interX2 = std::min(a.x + a.width,  b.x + b.width);
    float interY2 = std::min(a.y + a.height, b.y + b.height);

    float interW = std::max(0.0f, interX2 - interX1);
    float interH = std::max(0.0f, interY2 - interY1);
    float interArea = interW * interH;

    if (interArea == 0.0f) return 0.0f;

    float areaA = a.width * a.height;
    float areaB = b.width * b.height;
    float unionArea = areaA + areaB - interArea;

    return interArea / unionArea;
}
