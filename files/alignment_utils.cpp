#include "alignment_utils.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/calib3d.hpp>

/**
 * Standard InsightFace Reference Points for a 112x112 image.
 * These are the target coordinates for the 5 facial landmarks.
 * Defined here (in the .cpp) to avoid multiple-definition linker errors.
 */
static float dst_pts[5][2] = {
    {38.2946f, 51.6963f}, {73.5318f, 51.5014f}, // Eyes (Left, Right)
    {56.0252f, 71.7366f},                        // Nose Tip
    {41.5493f, 92.3655f}, {70.7299f, 92.2041f}   // Mouth Corners (Left, Right)
};

cv::Mat get_alignment_matrix(float src_pts[5][2]) {
    cv::Mat src(5, 2, CV_32FC1, src_pts);
    cv::Mat dst(5, 2, CV_32FC1, dst_pts);
    // estimateAffinePartial2D: similarity transform — preserves aspect ratio.
    return cv::estimateAffinePartial2D(src, dst);
}

void align_face_crop(cv::Mat &src_frame, cv::Mat &dst_face, float src_pts[5][2]) {
    cv::Mat M = get_alignment_matrix(src_pts);
    if (M.empty()) {
        dst_face = cv::Mat();
        return;
    }
    // Warp the full frame and produce a 112x112 crop in one step.
    cv::warpAffine(src_frame, dst_face, M, cv::Size(112, 112), cv::INTER_CUBIC);
}
