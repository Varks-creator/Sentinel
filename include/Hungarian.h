#pragma once
#include <vector>

// Solves the linear assignment problem using the Hungarian (Munkres) algorithm.
//
// Given a cost matrix where cost[i][j] is the cost of assigning worker i
// to job j, finds the assignment that minimizes total cost.
//
// Time complexity: O(n^3) where n = max(rows, cols).
// For MOT at typical scene density (< 50 tracks), this runs in < 1ms.
//
// Returns a list of (row, col) pairs representing the optimal assignment.
// Unassigned rows/cols are not included in the output.
std::vector<std::pair<int,int>> hungarianAssign(
    const std::vector<std::vector<float>>& costMatrix
);

// Build an IoU-based cost matrix for track-detection assignment.
// cost[i][j] = 1 - IoU(tracks[i].predictedBox, detections[j].box)
// A cost of 1.0 means zero overlap — maximum cost.
//
// Pairs where IoU < iouThreshold are gated out by setting cost = 1e9
// so the Hungarian algorithm never assigns them.
#include "KalmanTrack.h"
#include "Detection.h"

std::vector<std::vector<float>> buildCostMatrix(
    const std::vector<KalmanTrack>& tracks,
    const std::vector<Detection>&   detections,
    float                           iouThreshold = 0.30f
);
