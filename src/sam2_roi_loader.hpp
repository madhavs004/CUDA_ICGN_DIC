#pragma once

#include <vector>
#include <string>
#include <fstream>
#include <cstdio>
#include <iostream>
#include <opencv2/opencv.hpp>
#include "dic_kernels.hpp"  // For cuda_int2 type

class SAM2_ROI_Loader {
public:
    /**
     * Load ROI centers from SAM2-generated file
     * 
     * File format:
     *   nRois
     *   x1 y1
     *   x2 y2
     *   ...
     */
    static bool load_rois_from_file(const std::string& filepath,
                                   std::vector<cuda_int2>& rois) {
        std::ifstream file(filepath);
        if (!file.is_open()) {
            std::cerr << "[ERROR] Cannot open ROI file: " << filepath << std::endl;
            return false;
        }

        int nRois = 0;
        file >> nRois;

        if (nRois <= 0) {
            std::cerr << "[ERROR] Invalid number of ROIs: " << nRois << std::endl;
            return false;
        }

        rois.clear();
        rois.reserve(nRois);

        for (int i = 0; i < nRois; ++i) {
            int x, y;
            if (!(file >> x >> y)) {
                std::cerr << "[ERROR] Failed to read ROI " << i << std::endl;
                return false;
            }
            rois.push_back({x, y});
        }

        file.close();
        std::cout << "[ROI_LOADER] Loaded " << rois.size() << " ROI centers from: " 
                  << filepath << std::endl;

        return true;
    }

    /**
     * Validate ROI centers
     */
    static bool validate_rois(const std::vector<cuda_int2>& rois,
                             int image_width, int image_height, int subset_size) {
        int half = subset_size / 2;
        int valid_count = 0;
        int invalid_count = 0;

        for (const auto& roi : rois) {
            // Check if ROI center ± subset/2 is inside image
            if (roi.x - half >= 0 && roi.x + half < image_width &&
                roi.y - half >= 0 && roi.y + half < image_height) {
                valid_count++;
            } else {
                invalid_count++;
                std::fprintf(stderr, "[WARNING] ROI (%d, %d) partially outside image bounds\n",
                           roi.x, roi.y);
            }
        }

        std::cout << "[ROI_LOADER] Validation: " << valid_count << " valid, "
                  << invalid_count << " invalid ROIs" << std::endl;

        return invalid_count == 0;
    }

    /**
     * Generate grid-based ROI centers (fallback)
     */
    static void generate_grid_rois(std::vector<cuda_int2>& rois,
                                  int width, int height,
                                  int subset_size, int step_size) {
        rois.clear();
        int half = subset_size / 2;

        for (int y = half; y < height - half; y += step_size) {
            for (int x = half; x < width - half; x += step_size) {
                rois.push_back({x, y});
            }
        }

        std::cout << "[ROI_LOADER] Generated grid: " << rois.size() 
                  << " ROI centers" << std::endl;
    }

    /**
     * Load SAM2 mask image for filtering grid ROIs
     * Filters grid ROIs to keep only those inside the specimen mask
     */
    static void filter_rois_by_mask(std::vector<cuda_int2>& grid_rois,
                                    std::vector<int>& roi_channels,
                                    const std::string& mask_path,
                                    int subset_size) {
        // Try to load mask image
        cv::Mat mask = cv::imread(mask_path, cv::IMREAD_GRAYSCALE);
        
        if (mask.empty()) {
            std::cout << "[ROI_LOADER] SAM2 mask not found at: " << mask_path 
                      << ", using all grid ROIs" << std::endl;
            roi_channels.assign(grid_rois.size(), -1);
            return;
        }

        filter_rois_by_mask(grid_rois, roi_channels, mask, subset_size);
    }

    /**
     * Filter grid ROIs using a cv::Mat mask and extract channels
     */
    static void filter_rois_by_mask(std::vector<cuda_int2>& grid_rois,
                                    std::vector<int>& roi_channels,
                                    const cv::Mat& mask,
                                    int subset_size) {
        if (mask.empty()) {
            std::cout << "[ROI_LOADER] Empty mask provided, using all grid ROIs" << std::endl;
            roi_channels.assign(grid_rois.size(), -1);
            return;
        }

        int half = subset_size / 2;
        std::vector<cuda_int2> filtered_rois;
        std::vector<int> filtered_channels;

        for (const auto& roi : grid_rois) {
            // Check if ROI center is inside mask (foreground)
            if (roi.y >= 0 && roi.y < mask.rows && roi.x >= 0 && roi.x < mask.cols) {
                uint8_t pixel_val = mask.at<uint8_t>(roi.y, roi.x);
                if (pixel_val > 0) {  // Foreground pixel
                    filtered_rois.push_back(roi);
                    // Decode channel ID: 10->0, 20->1, 30->2, etc. (fallback to 0 if not an exact multiple)
                    int channel_id = (pixel_val / 10) - 1;
                    if (channel_id < 0) channel_id = 0;
                    filtered_channels.push_back(channel_id);
                }
            }
        }

        std::cout << "[ROI_LOADER] Filtered " << grid_rois.size() << " grid ROIs -> " 
                  << filtered_rois.size() << " inside warped mask" << std::endl;

        grid_rois = filtered_rois;
        roi_channels = filtered_channels;
    }

    /**
     * Warp SAM2 mask using displacement field to track specimen motion
     * @param mask Input mask (modified in-place)
     * @param u Horizontal displacement field (device pointer)
     * @param v Vertical displacement field (device pointer) 
     * @param width Image width
     * @param height Image height
     * @param pitchFloats Pitch of displacement arrays in floats
     */
    static void warp_mask_by_displacement(cv::Mat& mask, 
                                         const float* d_u, const float* d_v,
                                         int width, int height, int pitchFloats) {
        if (mask.empty()) return;

        // Copy displacement fields to host
        std::vector<float> h_u(width * height);
        std::vector<float> h_v(width * height);
        
        cudaMemcpy2D(h_u.data(), width * sizeof(float), d_u, pitchFloats * sizeof(float),
                     width * sizeof(float), height, cudaMemcpyDeviceToHost);
        cudaMemcpy2D(h_v.data(), width * sizeof(float), d_v, pitchFloats * sizeof(float),
                     width * sizeof(float), height, cudaMemcpyDeviceToHost);

        // Create map matrices for OpenCV remap
        cv::Mat map_x(height, width, CV_32F);
        cv::Mat map_y(height, width, CV_32F);

        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                int idx = y * width + x;
                // Map to original position (inverse warp)
                map_x.at<float>(y, x) = x - h_u[idx];  // Subtract displacement to go backwards
                map_y.at<float>(y, x) = y - h_v[idx];
            }
        }

        // Warp the mask
        cv::Mat warped_mask;
        cv::remap(mask, warped_mask, map_x, map_y, cv::INTER_NEAREST, cv::BORDER_CONSTANT, cv::Scalar(0));
        mask = warped_mask;
    }
};
