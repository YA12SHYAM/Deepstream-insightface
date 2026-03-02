#ifndef ALIGNMENT_UTILS_H
#define ALIGNMENT_UTILS_H

#include <opencv2/opencv.hpp>

/**
 * Declares the alignment matrix calculation. 
 * Implementation is hidden in the .cpp file.
 */
cv::Mat get_alignment_matrix(float src_pts[5][2]);

/**
 * Declares the high-level face warping function.
 */
void align_face_crop(cv::Mat &src_frame, cv::Mat &dst_face, float src_pts[5][2]);

#endif