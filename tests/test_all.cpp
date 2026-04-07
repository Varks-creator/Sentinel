#define CATCH_CONFIG_MAIN
#include <catch2/catch_all.hpp>
#include "Detection.h"
#include "KalmanTrack.h"
#include "Hungarian.h"

// ── IoU tests ─────────────────────────────────────────────────────────────────

TEST_CASE("IoU - identical boxes", "[iou]") {
    cv::Rect2f a(0, 0, 100, 100);
    REQUIRE(computeIoU(a, a) == Approx(1.0f));
}

TEST_CASE("IoU - no overlap", "[iou]") {
    cv::Rect2f a(0, 0, 10, 10);
    cv::Rect2f b(50, 50, 10, 10);
    REQUIRE(computeIoU(a, b) == Approx(0.0f));
}

TEST_CASE("IoU - 50% overlap", "[iou]") {
    cv::Rect2f a(0, 0, 10, 10);
    cv::Rect2f b(5, 0, 10, 10);
    float iou = computeIoU(a, b);
    REQUIRE(iou == Approx(1.0f / 3.0f).epsilon(0.01f));
}

// ── Kalman tests ──────────────────────────────────────────────────────────────

TEST_CASE("KalmanTrack - initializes from detection", "[kalman]") {
    Detection det;
    det.box     = cv::Rect2f(100, 200, 50, 80);
    det.conf    = 0.9f;
    det.classId = 0;
    det.label   = "person";

    KalmanTrack track(det);

    // Predicted box should be close to the initial detection.
    cv::Rect2f predicted = track.getBox();
    REQUIRE(predicted.x == Approx(det.box.x).epsilon(0.1f));
    REQUIRE(predicted.y == Approx(det.box.y).epsilon(0.1f));
}

TEST_CASE("KalmanTrack - constant velocity stays on track", "[kalman]") {
    // A stationary object — predict 10 frames, should stay near origin.
    Detection det;
    det.box     = cv::Rect2f(100, 100, 60, 90);
    det.conf    = 0.95f;
    det.classId = 0;

    KalmanTrack track(det);

    for (int i = 0; i < 10; i++) {
        track.predict();
        track.update(det);  // always same detection = no motion
    }

    cv::Rect2f predicted = track.getBox();
    REQUIRE(predicted.x == Approx(100.0f).epsilon(2.0f));
    REQUIRE(predicted.y == Approx(100.0f).epsilon(2.0f));
}

TEST_CASE("KalmanTrack - IDs are unique and increasing", "[kalman]") {
    Detection det;
    det.box = cv::Rect2f(0, 0, 50, 50);

    KalmanTrack t1(det);
    KalmanTrack t2(det);
    KalmanTrack t3(det);

    REQUIRE(t1.id() < t2.id());
    REQUIRE(t2.id() < t3.id());
}

// ── Hungarian tests ───────────────────────────────────────────────────────────

TEST_CASE("Hungarian - 1x1 trivial", "[hungarian]") {
    std::vector<std::vector<float>> cost = {{0.5f}};
    auto result = hungarianAssign(cost);
    REQUIRE(result.size() == 1);
    REQUIRE(result[0].first  == 0);
    REQUIRE(result[0].second == 0);
}

TEST_CASE("Hungarian - 2x2 obvious assignment", "[hungarian]") {
    // Row 0 clearly goes to col 0, row 1 to col 1.
    std::vector<std::vector<float>> cost = {
        {0.1f, 0.9f},
        {0.9f, 0.1f}
    };
    auto result = hungarianAssign(cost);
    REQUIRE(result.size() == 2);

    // Verify minimum cost assignment.
    float totalCost = 0.0f;
    for (auto& [r, c] : result) totalCost += cost[r][c];
    REQUIRE(totalCost == Approx(0.2f).epsilon(0.01f));
}

TEST_CASE("Hungarian - empty matrix", "[hungarian]") {
    std::vector<std::vector<float>> cost;
    auto result = hungarianAssign(cost);
    REQUIRE(result.empty());
}

TEST_CASE("Hungarian - rectangular 3x2", "[hungarian]") {
    std::vector<std::vector<float>> cost = {
        {0.1f, 0.5f},
        {0.3f, 0.2f},
        {0.8f, 0.4f}
    };
    auto result = hungarianAssign(cost);
    // Should assign 2 pairs (min of rows, cols).
    REQUIRE(result.size() == 2);
}
