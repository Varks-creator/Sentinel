#pragma once
#include "Detection.h"
#include <Eigen/Dense>
#include <opencv2/core.hpp>

// Lifecycle of a track.
enum class TrackState {
    New,        // seen for the first time — not yet confirmed
    Confirmed,  // seen in minHits frames — drawn on screen
    Lost,       // missed for 1+ frames — still predicting
    Deleted     // missed for maxAge frames — remove from tracker
};

// Tracks a single object across frames using a Kalman filter.
//
// State vector (8D):
//   [cx, cy, s, r, dcx, dcy, ds, dr]
//   cx, cy = bounding box center
//   s      = box area (scale)
//   r      = aspect ratio (width / height) — treated as constant
//   dcx, dcy, ds, dr = velocities of each above
//
// Observation vector (4D):
//   [cx, cy, s, r] — directly from the detection bounding box
//
// On predict(): state advances by one frame using constant velocity model.
// On update():  Kalman gain computed, state corrected with new measurement.
class KalmanTrack {
public:
    // Initialize track from the first detection.
    explicit KalmanTrack(const Detection& det);

    // Advance the state estimate by one frame (no measurement).
    // Call this every frame, whether or not a detection was matched.
    void predict();

    // Incorporate a matched detection to correct the state estimate.
    void update(const Detection& det);

    // Return the current predicted bounding box in pixel coordinates.
    cv::Rect2f getBox() const;

    // Unique track ID — assigned sequentially at construction.
    int id() const { return id_; }

    TrackState state() const { return state_; }
    void       setState(TrackState s) { state_ = s; }

    int hitStreak()  const { return hitStreak_; }
    int missStreak() const { return missStreak_; }
    int age()        const { return age_; }

    float lastConfidence() const { return lastConf_; }
    int   lastClassId()    const { return lastClassId_; }

private:
    // Convert a Detection box to a 4D measurement vector [cx, cy, s, r].
    Eigen::Vector4f boxToMeasurement(const cv::Rect2f& box) const;

    // Convert state vector back to a bounding box.
    cv::Rect2f stateToBox() const;

    // Kalman matrices — all fixed-size for performance.
    Eigen::Matrix<float, 8, 8> F_;  // state transition
    Eigen::Matrix<float, 4, 8> H_;  // observation model
    Eigen::Matrix<float, 8, 8> P_;  // state covariance
    Eigen::Matrix<float, 8, 8> Q_;  // process noise
    Eigen::Matrix<float, 4, 4> R_;  // measurement noise
    Eigen::Matrix<float, 8, 1> x_;  // state vector

    TrackState state_;
    int        id_;
    int        hitStreak_;   // consecutive frames with a matched detection
    int        missStreak_;  // consecutive frames without a detection
    int        age_;         // total frames this track has existed

    float lastConf_;
    int   lastClassId_;

    static int nextId_;
};
