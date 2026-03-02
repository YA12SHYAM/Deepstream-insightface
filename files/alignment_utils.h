#ifndef ALIGNMENT_UTILS_H
#define ALIGNMENT_UTILS_H

#include <opencv2/opencv.hpp>

/**
 * Calculate the 2x3 similarity transformation matrix to warp a face
 * to the standard InsightFace 112x112 canonical alignment.
 *
 * @param src_pts  5 source landmark points [5][2] from the detector
 * @return         2x3 warp matrix (empty if estimation fails)
 */
cv::Mat get_alignment_matrix(float src_pts[5][2]);

/**
 * Warp-and-crop a face from src_frame into a 112x112 aligned dst_face.
 *
 * @param src_frame  Full input frame (BGR or RGB cv::Mat)
 * @param dst_face   Output: 112x112 aligned face crop
 * @param src_pts    5 landmark points [5][2] from the detector
 */
void align_face_crop(cv::Mat &src_frame, cv::Mat &dst_face, float src_pts[5][2]);

#endif // ALIGNMENT_UTILS_H
