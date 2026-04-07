#include "Hungarian.h"
#include "Detection.h"
#include <algorithm>
#include <limits>
#include <numeric>

// ── Hungarian (Munkres) algorithm ────────────────────────────────────────────
//
// Solves the rectangular assignment problem in O(n^3).
// Adapted from the classic 4-step Munkres description.
//
// For MOT we use it to match N predicted track boxes to M detected boxes.
// The cost matrix is precomputed as (1 - IoU) so minimum cost = best overlap.

static constexpr float INF = std::numeric_limits<float>::max();

std::vector<std::pair<int,int>> hungarianAssign(
    const std::vector<std::vector<float>>& costIn)
{
    if (costIn.empty() || costIn[0].empty()) return {};

    int rows = static_cast<int>(costIn.size());
    int cols = static_cast<int>(costIn[0].size());
    int n    = std::max(rows, cols);

    // Pad to square matrix with large values.
    std::vector<std::vector<float>> cost(n, std::vector<float>(n, 1e9f));
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            cost[i][j] = costIn[i][j];

    // Step 1: subtract row minimum from each row.
    for (int i = 0; i < n; i++) {
        float rowMin = *std::min_element(cost[i].begin(), cost[i].end());
        for (int j = 0; j < n; j++) cost[i][j] -= rowMin;
    }

    // Step 2: subtract column minimum from each column.
    for (int j = 0; j < n; j++) {
        float colMin = INF;
        for (int i = 0; i < n; i++) colMin = std::min(colMin, cost[i][j]);
        for (int i = 0; i < n; i++) cost[i][j] -= colMin;
    }

    std::vector<int> rowCover(n, 0), colCover(n, 0);
    std::vector<std::vector<int>> mask(n, std::vector<int>(n, 0));

    // Step 3: find a zero and star it if no other starred zero in its row/col.
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            if (cost[i][j] == 0.0f && rowCover[i] == 0 && colCover[j] == 0) {
                mask[i][j] = 1;
                rowCover[i] = 1;
                colCover[j] = 1;
            }
        }
    }
    std::fill(rowCover.begin(), rowCover.end(), 0);
    std::fill(colCover.begin(), colCover.end(), 0);

    // Cover each column with a starred zero.
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            if (mask[i][j] == 1) colCover[j] = 1;

    // Iterate until all columns are covered (n starred zeros = optimal assignment).
    while (true) {
        int coveredCols = std::accumulate(colCover.begin(), colCover.end(), 0);
        if (coveredCols >= n) break;

        // Find an uncovered zero and prime it.
        int primeRow = -1, primeCol = -1;
        bool found = false;
        while (!found) {
            // Search for an uncovered zero.
            for (int i = 0; i < n && !found; i++) {
                for (int j = 0; j < n && !found; j++) {
                    if (cost[i][j] == 0.0f && rowCover[i] == 0 && colCover[j] == 0) {
                        mask[i][j] = 2;  // prime
                        primeRow = i; primeCol = j;
                        found = true;
                    }
                }
            }
            if (!found) {
                // No uncovered zero: find minimum uncovered value and adjust matrix.
                float minVal = INF;
                for (int i = 0; i < n; i++)
                    for (int j = 0; j < n; j++)
                        if (rowCover[i] == 0 && colCover[j] == 0)
                            minVal = std::min(minVal, cost[i][j]);

                for (int i = 0; i < n; i++)
                    for (int j = 0; j < n; j++) {
                        if (rowCover[i] == 1) cost[i][j] += minVal;
                        if (colCover[j] == 0) cost[i][j] -= minVal;
                    }
            }
        }

        // Check if there is a starred zero in the primed row.
        int starCol = -1;
        for (int j = 0; j < n; j++)
            if (mask[primeRow][j] == 1) { starCol = j; break; }

        if (starCol == -1) {
            // No starred zero in row — augment the path.
            std::vector<std::pair<int,int>> path = {{primeRow, primeCol}};
            while (true) {
                int r = -1;
                for (int i = 0; i < n; i++)
                    if (mask[i][path.back().second] == 1) { r = i; break; }
                if (r == -1) break;
                path.push_back({r, path.back().second});

                int c = -1;
                for (int j = 0; j < n; j++)
                    if (mask[path.back().first][j] == 2) { c = j; break; }
                path.push_back({path.back().first, c});
            }
            // Convert primes to stars and erase old stars in path.
            for (auto& [r, c] : path)
                mask[r][c] = (mask[r][c] == 1) ? 0 : 1;

            // Clear primes and row covers.
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++)
                    if (mask[i][j] == 2) mask[i][j] = 0;
            std::fill(rowCover.begin(), rowCover.end(), 0);
            std::fill(colCover.begin(), colCover.end(), 0);

            // Cover columns with starred zeros.
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++)
                    if (mask[i][j] == 1) colCover[j] = 1;
        } else {
            rowCover[primeRow] = 1;
            colCover[starCol]  = 0;
        }
    }

    // Extract assignments from starred zeros (only within original dimensions).
    std::vector<std::pair<int,int>> result;
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            if (mask[i][j] == 1) result.push_back({i, j});

    return result;
}

std::vector<std::vector<float>> buildCostMatrix(
    const std::vector<KalmanTrack>& tracks,
    const std::vector<Detection>&   detections,
    float                           iouThreshold)
{
    int n = static_cast<int>(tracks.size());
    int m = static_cast<int>(detections.size());

    std::vector<std::vector<float>> cost(n, std::vector<float>(m, 1.0f));

    for (int i = 0; i < n; i++) {
        cv::Rect2f predicted = tracks[i].getBox();
        for (int j = 0; j < m; j++) {
            float iou = computeIoU(predicted, detections[j].box);
            // Gate: if IoU is too low, set prohibitive cost.
            cost[i][j] = (iou >= iouThreshold) ? (1.0f - iou) : 1e9f;
        }
    }

    return cost;
}
