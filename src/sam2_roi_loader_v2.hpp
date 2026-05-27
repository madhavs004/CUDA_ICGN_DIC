#pragma once

#include <vector>
#include <string>
#include <fstream>
#include <cstdio>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <filesystem>
#include "dic_kernels.hpp"  // For cuda_int2 type

class SAM2_ROI_Loader {
public:
    /**
     * Load ROI centers from SAM2-generated file (single frame)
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
                  << filtered_rois.size() << " inside specimen mask" << std::endl;

        grid_rois = filtered_rois;
        roi_channels = filtered_channels;
    }

    /**
     * Load mask sequence from directory (SAM2 video output)
     * Expects files named: mask_frame_0000.png, mask_frame_0001.png, etc.
     * 
     * Returns: vector of masks, one per frame
     */
    static std::vector<cv::Mat> load_mask_sequence(const std::string& mask_dir) {
        std::vector<cv::Mat> masks;
        
        std::cout << "[ROI_LOADER] Loading mask sequence from: " << mask_dir << std::endl;
        
        if (!std::filesystem::exists(mask_dir)) {
            std::cerr << "[WARNING] Mask directory not found: " << mask_dir << std::endl;
            return masks;
        }
        
        // Find all mask_frame_*.png files
        std::vector<std::string> mask_files;
        for (const auto& entry : std::filesystem::directory_iterator(mask_dir)) {
            if (entry.path().filename().string().find("mask_frame_") != std::string::npos &&
                entry.path().extension() == ".png") {
                mask_files.push_back(entry.path().string());
            }
        }
        
        // Sort by frame number
        std::sort(mask_files.begin(), mask_files.end());
        
        // Load masks
        for (const auto& mask_file : mask_files) {
            cv::Mat mask = cv::imread(mask_file, cv::IMREAD_GRAYSCALE);
            if (!mask.empty()) {
                masks.push_back(mask);
            } else {
                std::cerr << "[WARNING] Failed to load mask: " << mask_file << std::endl;
            }
        }
        
        std::cout << "[ROI_LOADER] Loaded " << masks.size() << " frames from mask sequence" << std::endl;
        
        return masks;
    }

    /**
     * Get ROI centers for a specific frame from mask sequence
     */
    static void extract_rois_from_frame_mask(const cv::Mat& frame_mask,
                                            std::vector<cuda_int2>& rois,
                                            std::vector<int>& channels,
                                            std::vector<cuda_int2>& grid_rois,
                                            int subset_size) {
        if (frame_mask.empty()) {
            std::cout << "[ROI_LOADER] Empty frame mask, using grid ROIs" << std::endl;
            channels.assign(grid_rois.size(), -1);
            rois = grid_rois;
            return;
        }
        
        // Filter grid ROIs by this frame's mask
        std::vector<cuda_int2> temp_rois = grid_rois;
        std::vector<int> temp_channels;
        
        filter_rois_by_mask(temp_rois, temp_channels, frame_mask, subset_size);
        
        rois = temp_rois;
        channels = temp_channels;
    }

    /**
     * Hybrid tracking verification: compare SAM2 mask against DIC displacement
     * Returns similarity metric (0.0 to 1.0)
     * 
     * Purpose: Detect SAM2 tracking drift and trigger re-segmentation if needed
     */
    static float verify_mask_by_displacement(const cv::Mat& expected_mask,
                                            const float* d_u, const float* d_v,
                                            int width, int height, int pitchFloats,
                                            int frame_idx, int ref_frame_idx = 0) {
        if (expected_mask.empty()) return 1.0f;  // No mask to verify
        
        // Copy displacement fields to host
        std::vector<float> h_u(width * height);
        std::vector<float> h_v(width * height);
        
        cudaMemcpy2D(h_u.data(), width * sizeof(float), d_u, pitchFloats * sizeof(float),
                     width * sizeof(float), height, cudaMemcpyDeviceToHost);
        cudaMemcpy2D(h_v.data(), width * sizeof(float), d_v, pitchFloats * sizeof(float),
                     width * sizeof(float), height, cudaMemcpyDeviceToHost);
        
        // Accumulate displacement from reference frame
        std::vector<float> accum_u(width * height, 0.0f);
        std::vector<float> accum_v(width * height, 0.0f);
        
        // For now, just use current displacement (in practice, integrate from ref frame)
        for (int i = 0; i < width * height; ++i) {
            accum_u[i] = h_u[i];
            accum_v[i] = h_v[i];
        }
        
        // Create warped version of expected mask
        cv::Mat map_x(height, width, CV_32F);
        cv::Mat map_y(height, width, CV_32F);
        
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                int idx = y * width + x;
                // Forward warp: where pixels in reference frame move to
                map_x.at<float>(y, x) = x + accum_u[idx];
                map_y.at<float>(y, x) = y + accum_v[idx];
            }
        }
        
        cv::Mat warped_mask;
        cv::remap(expected_mask, warped_mask, map_x, map_y, cv::INTER_NEAREST, 
                  cv::BORDER_CONSTANT, cv::Scalar(0));
        
        // Compute Intersection over Union (IoU) with expected mask
        int intersection = 0, union_size = 0;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                uint8_t expected = expected_mask.at<uint8_t>(y, x);
                uint8_t warped = warped_mask.at<uint8_t>(y, x);
                
                if (expected > 0 || warped > 0) {
                    union_size++;
                    if (expected > 0 && warped > 0) {
                        intersection++;
                    }
                }
            }
        }
        
        float iou = union_size > 0 ? float(intersection) / float(union_size) : 1.0f;
        
        std::printf("[VERIFICATION] Frame %d IoU with SAM2 mask: %.4f\n", frame_idx, iou);
        
        // Flag for re-segmentation if drift exceeds threshold
        const float DRIFT_THRESHOLD = 0.85f;
        if (iou < DRIFT_THRESHOLD) {
            std::printf("[WARNING] SAM2 tracking drift detected at frame %d (IoU=%.4f < %.4f)\n",
                       frame_idx, iou, DRIFT_THRESHOLD);
        }
        
        return iou;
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

        // Quick check: if mean displacement is negligible, skip the warp entirely.
        // This avoids any mask change on static / near-static videos.
        double sum_abs = 0.0;
        int n_fg = 0;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                if (mask.at<uint8_t>(y, x) == 0) continue;
                int idx = y * width + x;
                sum_abs += std::abs(h_u[idx]) + std::abs(h_v[idx]);
                ++n_fg;
            }
        }
        double mean_disp = (n_fg > 0) ? sum_abs / n_fg : 0.0;
        if (mean_disp < 1.0) {
            // Displacement is sub-pixel noise — mask stays unchanged
            return;
        }

        // Forward-scatter warp: DIC displacement (u,v) means pixel at (x,y)
        // in the reference frame moved to (x+u, y+v) in the current frame.
        // Only move pixels with significant displacement (>= 1.0 px).
        cv::Mat warped_mask = cv::Mat::zeros(height, width, mask.type());

        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                uint8_t val = mask.at<uint8_t>(y, x);
                if (val == 0) continue;

                int idx = y * width + x;
                float du = h_u[idx];
                float dv = h_v[idx];
                float mag = std::abs(du) + std::abs(dv);

                if (mag < 1.0f) {
                    // Sub-pixel displacement: keep at original position
                    warped_mask.at<uint8_t>(y, x) = val;
                } else {
                    int nx = x + (int)std::round(du);
                    int ny = y + (int)std::round(dv);
                    if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                        warped_mask.at<uint8_t>(ny, nx) = val;
                    }
                }
            }
        }

        // Morphological closing fills gaps left by forward-scatter
        // discretization (multiple source pixels landing on the same
        // target, leaving neighbours empty).  A 7×7 kernel bridges
        // gaps up to 3 pixels wide — sufficient for step=10 grids.
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7));
        cv::morphologyEx(warped_mask, warped_mask, cv::MORPH_CLOSE, kernel);

        mask = warped_mask;
    }
};
