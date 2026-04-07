#include "Detector.h"
#include "Tracker.h"
#include <opencv2/opencv.hpp>
#include <chrono>
#include <iostream>
#include <unordered_map>
#include <string>
#include <vector>

// ── Visualization helpers ─────────────────────────────────────────────────────

// Generate a consistent BGR color for a given track ID.
// Same ID always gets the same color — determined by hashing the ID.
cv::Scalar idToColor(int id) {
    int r = (id * 73  + 100) % 200 + 55;
    int g = (id * 137 + 50)  % 200 + 55;
    int b = (id * 41  + 150) % 200 + 55;
    return cv::Scalar(b, g, r);
}

// Draw a filled rectangle with text label — cleaner than bare putText.
void drawLabel(cv::Mat& frame, const std::string& text,
               cv::Point origin, cv::Scalar color)
{
    int baseline = 0;
    cv::Size textSize = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX,
                                        0.55, 1, &baseline);
    cv::rectangle(frame,
        origin + cv::Point(0, baseline),
        origin + cv::Point(textSize.width + 4, -textSize.height - 4),
        color, cv::FILLED);
    cv::putText(frame, text, origin,
        cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(255,255,255), 1, cv::LINE_AA);
}

// ── Main ──────────────────────────────────────────────────────────────────────
int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: mot_tracker <model.onnx> <video_path|camera_id>\n";
        std::cerr << "  Example: ./mot_tracker models/yolov8n.onnx data/test.mp4\n";
        std::cerr << "  Example: ./mot_tracker models/yolov8n.onnx 0   (webcam)\n";
        return 1;
    }

    std::string modelPath = argv[1];
    std::string videoSrc  = argv[2];

    // ── Open video source ─────────────────────────────────────────────────────
    cv::VideoCapture cap;
    bool isCamera = (videoSrc.size() == 1 && std::isdigit(videoSrc[0]));
    if (isCamera)
        cap.open(std::stoi(videoSrc));
    else
        cap.open(videoSrc);

    if (!cap.isOpened()) {
        std::cerr << "Failed to open video source: " << videoSrc << "\n";
        return 1;
    }

    int frameW = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int frameH = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    std::cout << "Video: " << frameW << "x" << frameH << "\n";

    // ── Initialize detector and tracker ──────────────────────────────────────
    std::cout << "Loading model: " << modelPath << "\n";
    Detector detector(modelPath, /*nmsThresh=*/0.45f, /*confThresh=*/0.50f);

    TrackerConfig config;
    config.maxAge    = 3;    // coast for 3 frames before deleting
    config.minHits   = 2;    // confirm after 2 hits
    config.iouThresh = 0.30f;
    Tracker tracker(config);

    // ── Per-track trajectory history ──────────────────────────────────────────
    // Stores the last 60 center points for each track ID.
    std::unordered_map<int, std::vector<cv::Point>> trajectories;

    // ── Timing ───────────────────────────────────────────────────────────────
    int    frameCount = 0;
    double totalMs    = 0.0;

    cv::Mat frame;
    std::cout << "Running — press 'q' to quit\n";

    while (cap.read(frame)) {
        auto t0 = std::chrono::high_resolution_clock::now();

        // ── Detect ───────────────────────────────────────────────────────────
        std::vector<Detection> detections = detector.detect(frame);

        // ── Track ────────────────────────────────────────────────────────────
        const std::vector<KalmanTrack>& tracks = tracker.update(detections);

        auto t1 = std::chrono::high_resolution_clock::now();
        double frameMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        totalMs += frameMs;
        frameCount++;

        // ── Visualize ────────────────────────────────────────────────────────
        for (const auto& track : tracks) {
            if (track.state() != TrackState::Confirmed) continue;

            cv::Rect2f box    = track.getBox();
            int        id     = track.id();
            cv::Scalar color  = idToColor(id);

            // Clamp box to frame bounds.
            box &= cv::Rect2f(0, 0, (float)frameW, (float)frameH);
            if (box.width <= 0 || box.height <= 0) continue;

            // Draw bounding box.
            cv::rectangle(frame, box, color, 2);

            // Label: ID + class + confidence.
            std::string label = "#" + std::to_string(id)
                              + " " + std::to_string(static_cast<int>(track.lastConfidence() * 100)) + "%";
            drawLabel(frame, label, cv::Point((int)box.x, (int)box.y - 2), color);

            // Update trajectory.
            cv::Point center((int)(box.x + box.width / 2),
                             (int)(box.y + box.height / 2));
            auto& traj = trajectories[id];
            traj.push_back(center);
            if (traj.size() > 60) traj.erase(traj.begin());

            // Draw trajectory trail.
            for (int k = 1; k < static_cast<int>(traj.size()); k++) {
                float alpha = static_cast<float>(k) / traj.size();
                cv::Scalar faded = color * alpha;
                cv::line(frame, traj[k-1], traj[k], faded, 2, cv::LINE_AA);
            }
        }

        // Remove trajectories for deleted tracks.
        for (auto it = trajectories.begin(); it != trajectories.end(); ) {
            bool found = false;
            for (const auto& t : tracks)
                if (t.id() == it->first) { found = true; break; }
            it = found ? std::next(it) : trajectories.erase(it);
        }

        // ── HUD ──────────────────────────────────────────────────────────────
        double fps     = (totalMs > 0) ? (frameCount / (totalMs / 1000.0)) : 0.0;
        int activeCnt  = 0;
        for (const auto& t : tracks)
            if (t.state() == TrackState::Confirmed) activeCnt++;

        std::string hud = "FPS: " + std::to_string(static_cast<int>(fps))
                        + "  Tracks: " + std::to_string(activeCnt)
                        + "  Frame: " + std::to_string(frameCount);
        cv::putText(frame, hud, cv::Point(10, 28),
            cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(0,255,0), 2, cv::LINE_AA);

        cv::imshow("MOT Tracker", frame);
        if (cv::waitKey(1) == 'q') break;
    }

    // ── Summary ───────────────────────────────────────────────────────────────
    double avgFps = (totalMs > 0) ? (frameCount / (totalMs / 1000.0)) : 0.0;
    std::cout << "\n── Summary ──────────────────────────────\n";
    std::cout << "Frames processed : " << frameCount << "\n";
    std::cout << "Average FPS      : " << static_cast<int>(avgFps) << "\n";
    std::cout << "Average latency  : "
              << static_cast<int>(totalMs / frameCount) << " ms/frame\n";

    cap.release();
    cv::destroyAllWindows();
    return 0;
}
