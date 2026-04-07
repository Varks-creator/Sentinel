#pragma once
#include "KalmanTrack.h"
#include "Detection.h"
#include "Hungarian.h"
#include <vector>

// Configuration for the tracker — tune these on your dataset.
struct TrackerConfig {
    int   maxAge     = 3;    // frames to keep a track alive without a detection
    int   minHits    = 2;    // detections needed before a track is confirmed
    float iouThresh  = 0.30f; // minimum IoU to allow a track-detection match
};

// Manages the full multi-object tracking pipeline for one frame.
//
// Call update() once per frame with the frame's detections.
// It will:
//   1. Predict all existing track states forward one frame
//   2. Build a cost matrix (1 - IoU) between tracks and detections
//   3. Run the Hungarian algorithm to find optimal assignments
//   4. Update matched tracks, coast unmatched ones, create new ones
//   5. Delete tracks that have been lost for maxAge frames
//
// Returns only CONFIRMED tracks so new detections don't flicker on screen.
class Tracker {
public:
    explicit Tracker(const TrackerConfig& config = TrackerConfig{});

    // Process one frame of detections. Returns all confirmed active tracks.
    const std::vector<KalmanTrack>& update(const std::vector<Detection>& detections);

    // All tracks including New and Lost — useful for debugging.
    const std::vector<KalmanTrack>& allTracks() const { return tracks_; }

    int frameCount() const { return frameCount_; }

private:
    std::vector<KalmanTrack> tracks_;
    TrackerConfig            config_;
    int                      frameCount_;
};
