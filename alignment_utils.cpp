#include "alignment_utils.h"

/**
 * Standard InsightFace Reference Points for 112x112 alignment.
 * These are the target coordinates for the 5 facial landmarks.
 */
static float dst_pts[5][2] = {
    {38.2946f, 51.6963f}, {73.5318f, 51.5014f}, // Eyes
    {56.0252f, 71.7366f},                       // Nose
    {41.5493f, 92.3655f}, {70.7299f, 92.2041f}  // Mouth corners
};

cv::Mat get_alignment_matrix(float src_pts[5][2]) {
    cv::Mat src(5, 2, CV_32FC1, src_pts);
    cv::Mat dst(5, 2, CV_32FC1, dst_pts);
    // Calculates rotation, scaling, and translation
    return cv::estimateAffinePartial2D(src, dst);
}

void align_face_crop(cv::Mat &src_frame, cv::Mat &dst_face, float src_pts[5][2]) {
    cv::Mat M = get_alignment_matrix(src_pts);
    if (M.empty()) {
        dst_face = cv::Mat();
        return;
    }
    // Perform the high-quality cubic warp
    cv::warpAffine(src_frame, dst_face, M, cv::Size(112, 112), cv::INTER_CUBIC);
}