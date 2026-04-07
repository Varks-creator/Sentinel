#include "KalmanTrack.h"
#include <cmath>

int KalmanTrack::nextId_ = 1;

KalmanTrack::KalmanTrack(const Detection& det)
    : state_(TrackState::New)
    , id_(nextId_++)
    , hitStreak_(1)
    , missStreak_(0)
    , age_(1)
    , lastConf_(det.conf)
    , lastClassId_(det.classId)
{
    // ── State transition matrix F (8x8) ──────────────────────────────────────
    // Models constant velocity: position += velocity each frame.
    // Identity block for position, velocity stays constant.
    //
    //   [1 0 0 0 dt 0  0  0 ]   dt = 1 frame
    //   [0 1 0 0 0  dt 0  0 ]
    //   [0 0 1 0 0  0  dt 0 ]
    //   [0 0 0 1 0  0  0  dt]
    //   [0 0 0 0 1  0  0  0 ]
    //   [0 0 0 0 0  1  0  0 ]
    //   [0 0 0 0 0  0  1  0 ]
    //   [0 0 0 0 0  0  0  1 ]
    F_ = Eigen::Matrix<float, 8, 8>::Identity();
    F_(0, 4) = 1.0f;  // cx += dcx
    F_(1, 5) = 1.0f;  // cy += dcy
    F_(2, 6) = 1.0f;  // s  += ds
    F_(3, 7) = 1.0f;  // r  += dr

    // ── Observation matrix H (4x8) ────────────────────────────────────────────
    // We observe [cx, cy, s, r] directly — the first 4 state components.
    H_ = Eigen::Matrix<float, 4, 8>::Zero();
    H_(0, 0) = 1.0f;
    H_(1, 1) = 1.0f;
    H_(2, 2) = 1.0f;
    H_(3, 3) = 1.0f;

    // ── Process noise Q (8x8) ─────────────────────────────────────────────────
    // How much we trust the motion model. Higher = more responsive to changes,
    // but noisier. Lower = smoother but slower to react.
    Q_ = Eigen::Matrix<float, 8, 8>::Identity();
    Q_(0, 0) = 1.0f;   // position noise
    Q_(1, 1) = 1.0f;
    Q_(2, 2) = 1.0f;
    Q_(3, 3) = 1.0f;
    Q_(4, 4) = 0.01f;  // velocity noise — smaller = smoother velocity
    Q_(5, 5) = 0.01f;
    Q_(6, 6) = 0.0001f;
    Q_(7, 7) = 0.0001f;

    // ── Measurement noise R (4x4) ─────────────────────────────────────────────
    // How much we trust the detector. Higher = trust the Kalman prediction more.
    // Lower = trust the detection more.
    R_ = Eigen::Matrix<float, 4, 4>::Identity();
    R_(0, 0) = 1.0f;
    R_(1, 1) = 1.0f;
    R_(2, 2) = 10.0f;  // scale measurement is noisier than position
    R_(3, 3) = 10.0f;

    // ── State covariance P (8x8) ──────────────────────────────────────────────
    // High initial uncertainty — especially for velocity (we don't know it yet).
    P_ = Eigen::Matrix<float, 8, 8>::Identity();
    P_(0, 0) = 10.0f;
    P_(1, 1) = 10.0f;
    P_(2, 2) = 10.0f;
    P_(3, 3) = 10.0f;
    P_(4, 4) = 1e4f;  // high velocity uncertainty at start
    P_(5, 5) = 1e4f;
    P_(6, 6) = 1e4f;
    P_(7, 7) = 1e4f;

    // ── Initialize state from first detection ─────────────────────────────────
    Eigen::Vector4f z = boxToMeasurement(det.box);
    x_ = Eigen::Matrix<float, 8, 1>::Zero();
    x_(0) = z(0);  // cx
    x_(1) = z(1);  // cy
    x_(2) = z(2);  // s
    x_(3) = z(3);  // r
    // velocities start at 0 — unknown
}

void KalmanTrack::predict() {
    // Clamp scale velocity: don't let scale go negative.
    if (x_(6) + x_(2) <= 0) x_(6) = 0.0f;

    // Predict: x = F * x
    x_ = F_ * x_;

    // Predict covariance: P = F * P * F^T + Q
    P_ = F_ * P_ * F_.transpose() + Q_;

    age_++;
    missStreak_++;
    hitStreak_ = 0;
}

void KalmanTrack::update(const Detection& det) {
    // Innovation: y = z - H * x
    Eigen::Vector4f z = boxToMeasurement(det.box);
    Eigen::Vector4f y = z - H_ * x_;

    // Innovation covariance: S = H * P * H^T + R
    Eigen::Matrix<float, 4, 4> S = H_ * P_ * H_.transpose() + R_;

    // Kalman gain: K = P * H^T * S^-1
    Eigen::Matrix<float, 8, 4> K = P_ * H_.transpose() * S.inverse();

    // Update state: x = x + K * y
    x_ = x_ + K * y;

    // Update covariance: P = (I - K * H) * P
    Eigen::Matrix<float, 8, 8> I = Eigen::Matrix<float, 8, 8>::Identity();
    P_ = (I - K * H_) * P_;

    lastConf_    = det.conf;
    lastClassId_ = det.classId;
    hitStreak_++;
    missStreak_ = 0;
}

cv::Rect2f KalmanTrack::getBox() const {
    return stateToBox();
}

Eigen::Vector4f KalmanTrack::boxToMeasurement(const cv::Rect2f& box) const {
    float cx = box.x + box.width  / 2.0f;
    float cy = box.y + box.height / 2.0f;
    float s  = box.width * box.height;
    float r  = box.width / std::max(box.height, 1e-6f);
    return Eigen::Vector4f(cx, cy, s, r);
}

cv::Rect2f KalmanTrack::stateToBox() const {
    float cx = x_(0);
    float cy = x_(1);
    float s  = x_(2);
    float r  = x_(3);

    if (s <= 0) return cv::Rect2f(0, 0, 1, 1);

    float w = std::sqrt(s * r);
    float h = s / std::max(w, 1e-6f);

    return cv::Rect2f(cx - w / 2.0f, cy - h / 2.0f, w, h);
}
