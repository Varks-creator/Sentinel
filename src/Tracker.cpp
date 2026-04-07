#include "Tracker.h"
#include <algorithm>

Tracker::Tracker(const TrackerConfig& config)
    : config_(config), frameCount_(0) {}

const std::vector<KalmanTrack>& Tracker::update(const std::vector<Detection>& detections) {
    frameCount_++;

    // ── Step 1: predict all existing tracks forward one frame ─────────────────
    for (auto& track : tracks_) {
        track.predict();
    }

    // ── Step 2: build cost matrix and run Hungarian assignment ────────────────
    std::vector<std::pair<int,int>> assignments;
    std::vector<int> unmatchedTracks;
    std::vector<int> unmatchedDets;

    if (!tracks_.empty() && !detections.empty()) {
        auto costMatrix = buildCostMatrix(tracks_, detections, config_.iouThresh);
        auto rawAssign  = hungarianAssign(costMatrix);

        // Separate valid matches from gated-out assignments.
        std::vector<bool> trackMatched(tracks_.size(), false);
        std::vector<bool> detMatched(detections.size(), false);

        for (auto& [ti, di] : rawAssign) {
            if (costMatrix[ti][di] > 1e8f) {
                // This pair was gated out — treat both as unmatched.
                continue;
            }
            assignments.push_back({ti, di});
            trackMatched[ti] = true;
            detMatched[di]   = true;
        }

        for (int i = 0; i < static_cast<int>(tracks_.size()); i++)
            if (!trackMatched[i]) unmatchedTracks.push_back(i);

        for (int j = 0; j < static_cast<int>(detections.size()); j++)
            if (!detMatched[j]) unmatchedDets.push_back(j);

    } else {
        // Edge case: no tracks yet, or no detections this frame.
        for (int i = 0; i < static_cast<int>(tracks_.size()); i++)
            unmatchedTracks.push_back(i);
        for (int j = 0; j < static_cast<int>(detections.size()); j++)
            unmatchedDets.push_back(j);
    }

    // ── Step 3: update matched tracks ────────────────────────────────────────
    for (auto& [ti, di] : assignments) {
        tracks_[ti].update(detections[di]);
        if (tracks_[ti].hitStreak() >= config_.minHits)
            tracks_[ti].setState(TrackState::Confirmed);
    }

    // ── Step 4: handle unmatched tracks (coast or delete) ────────────────────
    for (int ti : unmatchedTracks) {
        tracks_[ti].setState(TrackState::Lost);
        if (tracks_[ti].missStreak() >= config_.maxAge)
            tracks_[ti].setState(TrackState::Deleted);
    }

    // ── Step 5: create new tracks from unmatched detections ──────────────────
    for (int di : unmatchedDets) {
        tracks_.emplace_back(detections[di]);
    }

    // ── Step 6: remove deleted tracks ────────────────────────────────────────
    tracks_.erase(
        std::remove_if(tracks_.begin(), tracks_.end(),
            [](const KalmanTrack& t) { return t.state() == TrackState::Deleted; }),
        tracks_.end()
    );

    return tracks_;
}
