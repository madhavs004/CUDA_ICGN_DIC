#include <opencv2/opencv.hpp>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <chrono>
#include "dic_kernels.hpp"
#include "sam2_roi_loader_v2.hpp"

using namespace std;

static inline int ceil_div(int a,int b){ return (a+b-1)/b; }

int strain_type = 0; // 0: exx, 1: eyy, 2: exy

// Chaining warps for re-referencing: W_final = W_incr ∘ W_total
ICGNParams compose_params(const ICGNParams& incr, const ICGNParams& total) {
    ICGNParams res;
    // Row 0
    res.ux = (1.0f + incr.ux) * (1.0f + total.ux) + incr.uy * total.vx - 1.0f;
    res.uy = (1.0f + incr.ux) * total.uy + incr.uy * (1.0f + total.vy);
    res.u  = (1.0f + incr.ux) * total.u + incr.uy * total.v + incr.u;
    // Row 1
    res.vx = incr.vx * (1.0f + total.ux) + (1.0f + incr.vy) * total.vx;
    res.vy = incr.vx * total.uy + (1.0f + incr.vy) * (1.0f + total.vy) - 1.0f;
    res.v  = incr.vx * total.u + (1.0f + incr.vy) * total.v + incr.v;
    return res;
}

int main(int argc, char** argv) {
    const char* video_path = nullptr;
    float scale_factor = 1.0f;   // downscale factor (1.0 = native)

    // Parse arguments: positional video path + optional --scale=<f>
    for (int i = 1; i < argc; ++i) {
        if (strncmp(argv[i], "--scale=", 8) == 0) {
            scale_factor = static_cast<float>(atof(argv[i] + 8));
            if (scale_factor <= 0.0f || scale_factor > 1.0f) {
                fprintf(stderr, "[WARN] Invalid --scale value '%.4f', clamping to 1.0\n", scale_factor);
                scale_factor = 1.0f;
            }
        } else {
            video_path = argv[i];
        }
    }
    if (!video_path) {
        video_path = "/home/madhav/Desktop/cuda-dic/Internship/DIC_2.mpg";
    }

    cv::VideoCapture cap;
    if (string(video_path) == "0") cap.open(0);
    else cap.open(video_path);
    if (!cap.isOpened()) {
        fprintf(stderr, "Failed to open video\n");
        return 1;
    }

    // Native dimensions from file
    int native_w = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int native_h = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));

    // Effective (processing) dimensions
    int w = max(1, static_cast<int>(native_w * scale_factor));
    int h = max(1, static_cast<int>(native_h * scale_factor));

    printf("Native video size : %dx%d\n", native_w, native_h);
    if (scale_factor < 0.999f)
        printf("Processing size   : %dx%d  (scale=%.2f)\n", w, h, scale_factor);
    else
        printf("Processing size   : %dx%d  (native)\n", w, h);
    printf("Controls: Press 1 for exx, 2 for eyy, 3 for exy, q or ESC to quit\n");

    uint8_t *d_ref_u8 = nullptr, *d_cur_u8 = nullptr;
    size_t pitchBytesRef = 0, pitchBytesCur = 0;
    cudaMallocPitch((void**)&d_ref_u8, &pitchBytesRef, w * sizeof(uint8_t), h);
    cudaMallocPitch((void**)&d_cur_u8, &pitchBytesCur, w * sizeof(uint8_t), h);

    float *d_u = nullptr, *d_v = nullptr;
    size_t pitchBytesF = 0;
    cudaMallocPitch((void**)&d_u, &pitchBytesF, w * sizeof(float), h);
    cudaMallocPitch((void**)&d_v, &pitchBytesF, w * sizeof(float), h);
    int pitchFloats = static_cast<int>(pitchBytesF / sizeof(float));
    cudaMemset(d_u, 0, pitchBytesF * h);
    cudaMemset(d_v, 0, pitchBytesF * h);

    // Cumulative displacement: tracks total motion from frame 0.
    // Unlike d_u/d_v (which reset at each re-reference), these NEVER reset.
    // Used for mask warping so the mask follows the object through the entire video.
    float *d_u_cumulative = nullptr, *d_v_cumulative = nullptr;
    cudaMallocPitch((void**)&d_u_cumulative, &pitchBytesF, w * sizeof(float), h);
    cudaMallocPitch((void**)&d_v_cumulative, &pitchBytesF, w * sizeof(float), h);
    cudaMemset(d_u_cumulative, 0, pitchBytesF * h);
    cudaMemset(d_v_cumulative, 0, pitchBytesF * h);

    // Temporary buffer: total displacement = cumulative + incremental
    float *d_u_total = nullptr, *d_v_total = nullptr;
    cudaMallocPitch((void**)&d_u_total, &pitchBytesF, w * sizeof(float), h);
    cudaMallocPitch((void**)&d_v_total, &pitchBytesF, w * sizeof(float), h);

    // Spare buffers for interpolation
    float *d_u_sparse = nullptr, *d_v_sparse = nullptr;
    cudaMallocPitch((void**)&d_u_sparse, &pitchBytesF, w * sizeof(float), h);
    cudaMallocPitch((void**)&d_v_sparse, &pitchBytesF, w * sizeof(float), h);

    float *d_exx_sparse = nullptr, *d_eyy_sparse = nullptr, *d_exy_sparse = nullptr;
    cudaMallocPitch((void**)&d_exx_sparse, &pitchBytesF, w * sizeof(float), h);
    cudaMallocPitch((void**)&d_eyy_sparse, &pitchBytesF, w * sizeof(float), h);
    cudaMallocPitch((void**)&d_exy_sparse, &pitchBytesF, w * sizeof(float), h);

    vector<cuda_int2> hcenters;
    const int subset = 31;   // larger subset = more texture, better-conditioned Hessian
    const int step = 10;
    const string sam2_mask_file = "rois_mask.png";
    
    cout << "\n=== Generating Grid-Based ROI Centers ===" << endl;
    SAM2_ROI_Loader::generate_grid_rois(hcenters, w, h, subset, step);
    
    cv::Mat original_mask, current_mask;
    bool use_dynamic_mask = false;
    const string parent_mask_file = "../rois_mask.png";

    auto try_load_mask = [&](const string &path) {
        cv::Mat mask = cv::imread(path, cv::IMREAD_GRAYSCALE);
        if (!mask.empty()) {
            original_mask = mask;
            current_mask = original_mask.clone();
            use_dynamic_mask = true;
            cout << "[DIC] Loaded SAM2 mask for dynamic warping: " << original_mask.size()
                 << " from " << path << endl;
            return true;
        }
        return false;
    };

    if (ifstream(sam2_mask_file).good()) {
        try_load_mask(sam2_mask_file);
    }
    if (!use_dynamic_mask && ifstream(parent_mask_file).good()) {
        try_load_mask(parent_mask_file);
    }

    vector<cuda_int2> full_grid = hcenters;
    vector<int> hchannels;

    if (!use_dynamic_mask) {
        cout << "\n[INFO] SAM2 mask not found, using full grid-based ROIs\n" << endl;
        hchannels.assign(hcenters.size(), -1);
    } else {
        SAM2_ROI_Loader::filter_rois_by_mask(hcenters, hchannels, original_mask, subset);
        cout << "[DIC] Initial ROIs filtered by SAM2 mask" << endl;
    }
    
    int nCenters = (int)hcenters.size();
    int max_centers = (int)full_grid.size(); // to allocate enough memory
    cuda_int2* d_centers = nullptr;
    cudaMalloc(&d_centers, sizeof(cuda_int2) * max_centers);
    cudaMemcpy(d_centers, hcenters.data(), sizeof(cuda_int2) * nCenters, cudaMemcpyHostToDevice);
    
    cout << "[DIC] Initial ROI centers: " << nCenters << endl;

    // Build spatial grid for O(1) IDW strain interpolation
    StrainGrid strain_grid{}; // zero-initialised — safe to pass to build/free
    build_strain_spatial_grid(strain_grid, hcenters.data(), nCenters, w, h, step);
    printf("[GRID] Spatial grid built: %dx%d cells (%d ROI centers)\n",
           strain_grid.grid_w, strain_grid.grid_h, nCenters);
    
    // ICGN structures allocation
    ICGNParams* d_params;
    ICGNPrecomp* d_precomp;
    float* d_sdi_store;
    int* d_converged;
    
    cudaMalloc(&d_params, sizeof(ICGNParams) * max_centers);
    cudaMalloc(&d_precomp, sizeof(ICGNPrecomp) * max_centers);
    cudaMalloc(&d_sdi_store, sizeof(float) * max_centers * subset * subset * 6);
    cudaMalloc(&d_converged, sizeof(int) * max_centers);
    cudaMemset(d_params, 0, sizeof(ICGNParams) * max_centers);

    float *d_exx = nullptr, *d_eyy = nullptr, *d_exy = nullptr;
    cudaMallocPitch((void**)&d_exx, &pitchBytesF, w * sizeof(float), h);
    cudaMallocPitch((void**)&d_eyy, &pitchBytesF, w * sizeof(float), h);
    cudaMallocPitch((void**)&d_exy, &pitchBytesF, w * sizeof(float), h);

    cv::Mat frame, gray;
    cap >> frame;
    if (frame.empty()) return 0;
    // Downscale if required
    if (scale_factor < 0.999f && !frame.empty()) {
        cv::resize(frame, frame, cv::Size(w, h), 0, 0, cv::INTER_AREA);
    }
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    cudaMemcpy2D(d_ref_u8, pitchBytesRef, gray.data, gray.step[0], w * sizeof(uint8_t), h, cudaMemcpyHostToDevice);

    // Adaptive iterations:
    //   cold_iters (50) — used on frame 1 and immediately after re-referencing,
    //                      where params reset to 0 and need full convergence.
    //   warm_iters (20) — used on all other frames; the previous frame's result
    //                      is kept as initial guess, so ICGN converges in ~5-8 iters.
    // This restores real-time FPS (19/20 frames use warm_iters) while preserving
    // the accuracy gains from subset=31 and the 4-pt Richardson gradient.
    const int cold_iters = 50;
    const int warm_iters = 20;
    float conv_threshold = 1e-4f; // 0.0001 px — excellent-range convergence
    int win = subset;
    int frame_idx = 1; // Start at 1, since frame 0 is the reference
    const int reref_interval = 20;  // longer interval reduces warp composition error
    bool is_cold_frame = true;  // first frame always needs full convergence
    
    // h_params_cumulative stores the total warp from frame 0 to the current reference frame
    vector<ICGNParams> h_params_cumulative(max_centers, {0,0,0,0,0,0});
    vector<ICGNParams> h_params(max_centers);
    
    auto t_start = chrono::high_resolution_clock::now();
    auto t_last = t_start;
    int fps_counter = 0;
    const int fps_report_interval = 30;

    cudaTextureObject_t texRef = makeTex2D_u8(d_ref_u8, w, h, pitchBytesRef);
    precompute_icgn(texRef, d_centers, nCenters, subset, d_precomp, d_sdi_store, 0);

    cv::namedWindow("Multi-Channel DIC Strain", cv::WINDOW_NORMAL);
    cv::setWindowProperty("Multi-Channel DIC Strain", cv::WND_PROP_ASPECT_RATIO, cv::WINDOW_KEEPRATIO);
    // Set a reasonable initial size (e.g., 1280 wide, auto height)
    cv::resizeWindow("Multi-Channel DIC Strain", 1280, 720);

    while (true) {
        cap >> frame;
        if (frame.empty()) break;
        // Downscale to processing resolution before any GPU work
        if (scale_factor < 0.999f) {
            cv::resize(frame, frame, cv::Size(w, h), 0, 0, cv::INTER_AREA);
        }
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
        cudaMemcpy2D(d_cur_u8, pitchBytesCur, gray.data, gray.step[0], w * sizeof(uint8_t), h, cudaMemcpyHostToDevice);
        
        // Re-referencing check was moved to the end of the loop to ensure the current frame is processed before swap
        if (false) { // Placeholder for the block moved below
        }

        cudaTextureObject_t texCur = makeTex2D_u8(d_cur_u8, w, h, pitchBytesCur);
        cudaMemset(d_converged, 0, sizeof(int) * nCenters);

        int max_iters = is_cold_frame ? cold_iters : warm_iters;
        is_cold_frame = false;  // subsequent frames are warm
        run_icgn(texRef, texCur, w, h,
                 d_centers, nCenters, win, d_params, d_precomp, d_sdi_store,
                 max_iters, conv_threshold, d_converged, 0);
                 
        cudaDestroyTextureObject(texCur);

        // Scatter sparse results
        cudaMemset(d_u_sparse, 0, pitchBytesF * h);
        cudaMemset(d_v_sparse, 0, pitchBytesF * h);
        cudaMemset(d_exx_sparse, 0, pitchBytesF * h);
        cudaMemset(d_eyy_sparse, 0, pitchBytesF * h);
        cudaMemset(d_exy_sparse, 0, pitchBytesF * h);
        
        scatter_params_to_fields(d_params, d_centers, nCenters,
                                 d_u_sparse, d_v_sparse, w, h, pitchFloats, step,
                                 d_exx_sparse, d_eyy_sparse, d_exy_sparse, 0);

        // ── Dynamic mask warping (every 5 frames to reduce CPU load) ────
        const int WARP_INTERVAL = 5;
        interpolate_displacement_dense(d_u_sparse, d_v_sparse, w, h, pitchFloats, d_centers, nCenters, step,
                                          0, 0, -1, -1,  // full-frame mode (roi_max < roi_min)
                                          d_u, d_v, 0);
        if (use_dynamic_mask && frame_idx % WARP_INTERVAL == 0) {
            // Compute TOTAL displacement from frame 0 = cumulative + current incremental
            // This is the key fix: d_u/d_v are incremental (reset at each reref),
            // but the mask must track the object from frame 0 through the entire video.
            launch_add_displacement_fields(d_u_total, d_v_total,
                                            d_u_cumulative, d_v_cumulative,
                                            d_u, d_v,
                                            w, h, pitchFloats, 0);

            // Warp original mask using TOTAL displacement (not incremental)
            current_mask = original_mask.clone();
            SAM2_ROI_Loader::warp_mask_by_displacement(current_mask, d_u_total, d_v_total, w, h, pitchFloats);

            vector<cuda_int2> filtered_centers = full_grid;
            vector<int> filtered_channels;
            SAM2_ROI_Loader::filter_rois_by_mask(filtered_centers, filtered_channels, current_mask, subset);

            if (!filtered_centers.empty() && filtered_centers.size() <= (size_t)max_centers) {
                int new_count = (int)filtered_centers.size();
                float change_pct = fabsf((float)(new_count - nCenters)) / fmaxf((float)nCenters, 1.0f);
                bool significant_change = (change_pct > 0.02f);  // > 2% change

                if (significant_change) {
                    printf("[MASK] ROI count changed: %d → %d (%.1f%%, frame %d)\n",
                           nCenters, new_count, change_pct * 100.0f, frame_idx);
                    nCenters = new_count;
                    hcenters = filtered_centers;
                    hchannels = filtered_channels;
                    cudaMemcpy(d_centers, filtered_centers.data(), sizeof(cuda_int2) * nCenters, cudaMemcpyHostToDevice);
                    build_strain_spatial_grid(strain_grid, hcenters.data(), nCenters, w, h, step);

                    // Re-run ICGN precomputation for the new center positions
                    precompute_icgn(texRef, d_centers, nCenters, subset, d_precomp, d_sdi_store, 0);
                    cudaMemset(d_params, 0, sizeof(ICGNParams) * nCenters);
                    is_cold_frame = true;
                }
            }
        }

        interpolate_strain_dense_grid(d_exx_sparse, d_eyy_sparse, d_exy_sparse,
                                      w, h, pitchFloats,
                                      d_centers, strain_grid,
                                      d_exx, d_eyy, d_exy, 0);

        // ── CSV Export (buffered: copy + write every 10 frames) ──────────
        static ofstream csv_file("multi_channel_results.csv");
        static string csv_buf;
        if (frame_idx == 1) {
            csv_file << "Frame,RegionID,ROI_ID,X,Y,U,V,EXX,EYY,EXY\n";
        }
        // Device→host copy every 10 frames to avoid per-frame PCIe sync latency
        const int CSV_INTERVAL = 10;
        if (frame_idx % CSV_INTERVAL == 0 || frame_idx == 1) {
            cudaMemcpy(h_params.data(), d_params, sizeof(ICGNParams) * nCenters, cudaMemcpyDeviceToHost);
            char row[256];
            for (int i = 0; i < nCenters; ++i) {
                // Calculate cumulative parameters for export
                ICGNParams p_cum = compose_params(h_params[i], h_params_cumulative[i]);

                snprintf(row, sizeof(row), "%d,%d,%d,%d,%d,%.5f,%.5f,%.5f,%.5f,%.5f\n",
                    frame_idx, hchannels[i], i,
                    hcenters[i].x, hcenters[i].y,
                    p_cum.u, p_cum.v,
                    p_cum.ux, p_cum.vy,
                    0.5f * (p_cum.uy + p_cum.vx));
                csv_buf += row;
            }
            csv_file << csv_buf;
            csv_buf.clear();
        }

        static bool show_dots = true;
        const bool ENABLE_VISUALIZATION = true;
        
        if (ENABLE_VISUALIZATION) {
            // Only copy the active strain channel (not all three)
            vector<float> h_strain(w * h);
            float* d_strain = (strain_type == 0) ? d_exx : (strain_type == 1) ? d_eyy : d_exy;
            cudaMemcpy2D(h_strain.data(), w * sizeof(float), d_strain, pitchBytesF, w * sizeof(float), h, cudaMemcpyDeviceToHost);

            cv::Mat strain_mat(h, w, CV_32F, h_strain.data());
            cv::Mat mask_u8 = cv::Mat::ones(strain_mat.size(), CV_8U);
            if (use_dynamic_mask && !current_mask.empty()) {
                if (current_mask.size() == strain_mat.size()) mask_u8 = current_mask;
                else cv::resize(current_mask, mask_u8, strain_mat.size(), 0, 0, cv::INTER_NEAREST);
            }

            double min_strain, max_strain;
            cv::minMaxLoc(strain_mat, &min_strain, &max_strain, NULL, NULL, mask_u8 > 0);

            // Ensure some range for visibility
            if (abs(max_strain - min_strain) < 1e-5) {
                min_strain = -0.005; max_strain = 0.005;
            }

            const char* strain_names[3] = {"exx", "eyy", "exy"};
            cv::Mat strain_vis_8u, colored_strain, heatmap_part;
            cv::Mat overlay = frame.clone();

            strain_mat.convertTo(strain_vis_8u, CV_8U, 255.0 / (max_strain - min_strain), -min_strain * 255.0 / (max_strain - min_strain));
            cv::applyColorMap(strain_vis_8u, colored_strain, cv::COLORMAP_JET);
            
            if (colored_strain.size() != frame.size()) cv::resize(colored_strain, colored_strain, frame.size());
            
            cv::addWeighted(frame, 0.6, colored_strain, 0.4, 0, heatmap_part);
            heatmap_part.copyTo(overlay, mask_u8 > 0);
            
            // Add text info
            char info[128];
            sprintf(info, "Type: %s | Range: [%.4f, %.4f]", strain_names[strain_type], min_strain, max_strain);
            cv::putText(overlay, info, cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255,255,255), 2);
            cv::putText(overlay, "Press D to toggle dots, 1-3 for strain type", cv::Point(10, 60), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255,255,255), 1);

            // Draw multi-channel ROI dots
            vector<cv::Scalar> colors = {
                cv::Scalar(0, 0, 255),   // Red (Channel 0)
                cv::Scalar(0, 255, 0),   // Green (Channel 1)
                cv::Scalar(255, 0, 0),   // Blue (Channel 2)
                cv::Scalar(0, 255, 255), // Yellow (Channel 3)
                cv::Scalar(255, 0, 255), // Magenta
                cv::Scalar(255, 255, 0), // Cyan
                cv::Scalar(255, 0, 128), // Purple
                cv::Scalar(255, 128, 0)  // Orange
            };

            if (show_dots) {
                for (int i = 0; i < nCenters; ++i) {
                    int cx = hcenters[i].x;
                    int cy = hcenters[i].y;
                    int ch = hchannels[i];
                    if (ch >= 0) {
                        cv::Scalar color = colors[ch % colors.size()];
                        cv::circle(overlay, cv::Point(cx, cy), 1, color, -1);
                    }
                }
            }

            cv::imshow("Multi-Channel DIC Strain", overlay);
            // waitKey(1) — minimum delay; was 30ms (= 33 FPS ceiling removed)
            int key = cv::waitKey(1);
            if (key == 'q' || key == 'Q' || key == 27) break;
            
            // Handle both standard keys and NumPad keys
            if (key == '1') strain_type = 0;
            else if (key == '2') strain_type = 1;
            else if (key == '3') strain_type = 2;
            else if (key == 'd' || key == 'D') show_dots = !show_dots;
        }
        
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        }
        
        fps_counter++;
        if (fps_counter % fps_report_interval == 0) {
            auto t_now = chrono::high_resolution_clock::now();
            auto elapsed = chrono::duration_cast<chrono::milliseconds>(t_now - t_last).count();
            double current_fps = (fps_report_interval * 1000.0) / elapsed;
            printf("Frame %d: %.2f FPS (frame time: %.2f ms)\n", frame_idx, current_fps, elapsed / (double)fps_report_interval);
            t_last = t_now;
        }
        // ── Re-referencing (Moved to end to ensure frame analysis is logged) ──
        if (frame_idx % reref_interval == 0 && frame_idx > 0) {
            cout << "  [Re-referencing at frame " << frame_idx << "]" << endl;
            
            // Accumulate current incremental ICGN params into cumulative total
            cudaMemcpy(h_params.data(), d_params, sizeof(ICGNParams) * nCenters, cudaMemcpyDeviceToHost);
            for (int i = 0; i < nCenters; ++i) {
                h_params_cumulative[i] = compose_params(h_params[i], h_params_cumulative[i]);
            }

            // ── KEY FIX: Accumulate incremental displacement into cumulative ──
            // This must happen BEFORE resetting d_u/d_v to zero.
            // The cumulative buffer tracks total displacement from frame 0,
            // ensuring the mask follows the object even after re-referencing.
            launch_accumulate_displacement(d_u_cumulative, d_v_cumulative,
                                            d_u, d_v, w, h, pitchFloats, 0);
            cudaDeviceSynchronize();  // ensure accumulation completes before reset

            is_cold_frame = true;  // next frame starts from zero — needs full iters
            cudaMemset(d_u, 0, pitchBytesF * h);
            cudaMemset(d_v, 0, pitchBytesF * h);
            cudaMemset(d_params, 0, sizeof(ICGNParams) * max_centers);

            swap(d_ref_u8, d_cur_u8);
            swap(pitchBytesRef, pitchBytesCur);

            cudaDestroyTextureObject(texRef);
            texRef = makeTex2D_u8(d_ref_u8, w, h, pitchBytesRef);

            // ── KEY FIX: Use current_mask (warped), NOT original_mask ──
            // The old code used original_mask here, which snapped ROIs back to
            // frame-0 positions every reref_interval frames.
            if (use_dynamic_mask) {
                hcenters = full_grid;
                SAM2_ROI_Loader::filter_rois_by_mask(hcenters, hchannels, current_mask, subset);
                nCenters = (int)hcenters.size();
                cudaMemcpy(d_centers, hcenters.data(), sizeof(cuda_int2) * nCenters, cudaMemcpyHostToDevice);
                // Rebuild spatial grid after re-referencing
                build_strain_spatial_grid(strain_grid, hcenters.data(), nCenters, w, h, step);
                printf("[REREF] Using warped mask — %d ROIs at frame %d\n", nCenters, frame_idx);
            }
            precompute_icgn(texRef, d_centers, nCenters, subset, d_precomp, d_sdi_store, 0);
        }

        frame_idx++;
    }

    auto t_end = chrono::high_resolution_clock::now();
    auto total_elapsed = chrono::duration_cast<chrono::milliseconds>(t_end - t_start).count();
    double avg_fps = (frame_idx * 1000.0) / max(total_elapsed, 1L);
    cout << "Video ended at frame " << frame_idx << endl;
    cout << "Average FPS: " << avg_fps << endl;

    cudaFree(d_ref_u8);
    cudaFree(d_cur_u8);
    cudaFree(d_u);
    cudaFree(d_v);
    cudaFree(d_u_cumulative);
    cudaFree(d_v_cumulative);
    cudaFree(d_u_total);
    cudaFree(d_v_total);
    cudaFree(d_u_sparse);
    cudaFree(d_v_sparse);
    cudaFree(d_exx_sparse);
    cudaFree(d_eyy_sparse);
    cudaFree(d_exy_sparse);
    cudaFree(d_centers);
    cudaFree(d_params);
    cudaFree(d_precomp);
    cudaFree(d_sdi_store);
    cudaFree(d_converged);
    cudaFree(d_exx);
    cudaFree(d_eyy);
    cudaFree(d_exy);
    cudaDestroyTextureObject(texRef);
    free_strain_spatial_grid(strain_grid);
    cv::destroyAllWindows();

    return 0;
}