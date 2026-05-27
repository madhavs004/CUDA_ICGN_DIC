#!/usr/bin/env python3
"""
SAM ROI Extractor for CUDA DIC
Interactive SAM-based ROI extraction with point selection and mask merging.
"""

import sys
import os
import json
import numpy as np
import cv2
from pathlib import Path
import torch

from segment_anything import sam_model_registry, SamPredictor


class SAMROIExtractor:
    """ROI Extractor using SAM (Segment Anything Model)"""

    def __init__(self, model_type="vit_b", checkpoint_path=None, device="cuda"):
        """
        Initialize SAM model

        Args:
            model_type: SAM model variant ("vit_b", "vit_l", "vit_h")
            checkpoint_path: Path to SAM checkpoint (if None, uses default)
            device: "cuda" or "cpu"
        """
        self.device = device
        self.model_type = model_type

        if checkpoint_path is None:
            checkpoint_path = "/home/madhav/Desktop/cuda-dic/checkpoints/sam_vit_b_01ec64.pth"

        print(f"[SAM] Loading {model_type} model from: {checkpoint_path}")

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"SAM checkpoint not found: {checkpoint_path}")

        sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
        sam.to(device=device)

        self.predictor = SamPredictor(sam)
        print(f"[SAM] Model loaded and ready on {device}")

        self.points = []

    def _save_first_frame_from_video(self, video_path, output_jpg="first_frame.jpg"):
        """Extract and save the first frame from a video file."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")

        ret, frame = cap.read()
        cap.release()
        if not ret or frame is None:
            raise ValueError(f"Cannot read first frame from video: {video_path}")

        success = cv2.imwrite(output_jpg, frame)
        if not success:
            raise IOError(f"Could not write first frame image to: {output_jpg}")

        print(f"[SAM] Extracted first frame from video and saved to: {output_jpg}")
        return frame

    def _load_image(self, image_path):
        """Load a BGR image, first frame from video, or first image from a folder."""
        import os
        import glob

        # 1. Check if it's a directory
        if os.path.isdir(image_path):
            print(f"[SAM] Path is a directory, searching for images in: {image_path}")
            # Look for common image extensions
            exts = ['*.jpg', '*.jpeg', '*.png', '*.tif', '*.tiff', '*.bmp']
            image_files = []
            for ext in exts:
                image_files.extend(glob.glob(os.path.join(image_path, ext)))
                image_files.extend(glob.glob(os.path.join(image_path, ext.upper())))
            
            if not image_files:
                raise IOError(f"No images found in directory: {image_path}")
            
            image_files.sort()
            image_path = image_files[0]
            print(f"[SAM] Using first image found: {image_path}")

        # 2. Try loading as a direct image
        image_bgr = cv2.imread(image_path)
        
        # 3. Fallback to video frame extraction
        if image_bgr is None:
            print(f"[SAM] Direct image load failed, attempting video frame extraction...")
            image_bgr = self._save_first_frame_from_video(image_path, output_jpg="first_frame.jpg")

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w = image_rgb.shape[:2]
        print(f"[SAM] Image loaded: {w}x{h}")
        return image_bgr, image_rgb

    def _mouse_callback(self, event, x, y, flags, param):
        """Mouse callback for left-click point selection."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.points.append((x, y))
            print(f"[SAM] Click point {len(self.points)}: ({x}, {y})")

    def _select_points(self, image_bgr, max_points=20):
        """
        Open an OpenCV window and let the user click points.
        Press Enter to confirm, ESC to cancel.
        """
        self.points = []
        window_name = "SAM ROI Selector - click points, Enter to confirm"

        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window_name, self._mouse_callback)

        while True:
            display = image_bgr.copy()

            for idx, (x, y) in enumerate(self.points):
                # Cycle colors for selection dots
                colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255), (255, 255, 0)]
                color = colors[idx % len(colors)]
                cv2.circle(display, (x, y), 8, color, -1)
                cv2.putText(display,
                            str(idx + 1),
                            (x + 12, y - 12),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (255, 255, 255),
                            2)

            cv2.putText(display,
                        f"Clicks: {len(self.points)} | Enter: Start | ESC: Cancel | U: Undo",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 255, 255),
                        2)

            cv2.imshow(window_name, display)
            key = cv2.waitKey(50) & 0xFF

            if key in (13, 10):
                break
            if key == 27:
                self.points = []
                break
            if key == ord('u') or key == ord('U') or key == 8: # 8 is Backspace
                if len(self.points) > 0:
                    p = self.points.pop()
                    print(f"[SAM] Undid last click: {p}")
            if len(self.points) >= max_points:
                break

        cv2.destroyWindow(window_name)
        print(f"[SAM] Selected {len(self.points)} points")
        return self.points

    def _select_best_mask(self, masks, scores, score_tol=0.05):
        """Select the best SAM mask by score, with area fallback when scores are similar."""
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
        best_area = int(np.sum(masks[best_idx] > 0))

        for idx, score in enumerate(scores):
            score = float(score)
            area = int(np.sum(masks[idx] > 0))
            if score > best_score + score_tol:
                best_idx = idx
                best_score = score
                best_area = area
            elif abs(score - best_score) <= score_tol and area > best_area:
                best_idx = idx
                best_area = area

        return masks[best_idx].astype(bool)

    def _compute_iou(self, mask_a, mask_b):
        """Compute IoU between two boolean masks."""
        a = mask_a > 0
        b = mask_b > 0
        intersection = np.logical_and(a, b).sum()
        union = np.logical_or(a, b).sum()
        if union == 0:
            return 0.0
        return float(intersection) / float(union)

    def _compute_centroid(self, mask):
        """Compute centroid of a mask."""
        y, x = np.where(mask > 0)
        if x.size == 0:
            return None
        return (float(x.mean()), float(y.mean()))

    def _compute_centroid_distance(self, mask_a, mask_b):
        """Compute centroid distance between two masks."""
        c1 = self._compute_centroid(mask_a)
        c2 = self._compute_centroid(mask_b)
        if c1 is None or c2 is None:
            return np.inf
        return float(np.hypot(c1[0] - c2[0], c1[1] - c2[1]))

    def _are_masks_connected(self, mask_a, mask_b, dilation_size=15):
        """
        Decide whether two masks become connected after dilation/closing.
        Uses cv2 dilation and connected components.
        """
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                          (dilation_size, dilation_size))

        a = cv2.dilate((mask_a > 0).astype(np.uint8), kernel, iterations=1)
        b = cv2.dilate((mask_b > 0).astype(np.uint8), kernel, iterations=1)
        union = cv2.bitwise_or(a, b)
        union = cv2.morphologyEx(union, cv2.MORPH_CLOSE, kernel)

        num_labels, _ = cv2.connectedComponents(union)
        return num_labels == 2

    def _should_merge(self, mask_a, mask_b):
        """
        Never merge masks; keep 1 click = 1 channel.
        """
        return False

    def _merge_masks_into_channels(self, raw_masks, click_points):
        """Merge raw masks into final channels preserving click mapping."""
        groups = []
        for mask, point in zip(raw_masks, click_points):
            groups.append({
                "mask": mask.astype(bool),
                "click_points": [point]
            })

        merged = True
        while merged:
            merged = False
            i = 0
            while i < len(groups):
                j = i + 1
                while j < len(groups):
                    if self._should_merge(groups[i]["mask"], groups[j]["mask"]):
                        groups[i]["mask"] = np.logical_or(groups[i]["mask"],
                                                            groups[j]["mask"]).astype(bool)
                        groups[i]["click_points"].extend(groups[j]["click_points"])
                        del groups[j]
                        merged = True
                    else:
                        j += 1
                i += 1

        return groups

    def extract_rois_from_image(self, image_path, subset_size=21, step_size=10):
        """
        Extract ROI centers from image/video using interactive SAM and channel merging.
        Returns a JSON-friendly channels structure.
        """
        image_bgr, image_rgb = self._load_image(image_path)
        click_points = self._select_points(image_bgr, max_points=20)
        if len(click_points) == 0:
            print("[SAM] No click points selected.")
            empty_mask = np.zeros((image_rgb.shape[0], image_rgb.shape[1]), dtype=np.uint8)
            return {"num_channels": 0, "channels": []}, empty_mask

        self.predictor.set_image(image_rgb)

        raw_masks = []
        for idx, point in enumerate(click_points):
            input_point = np.array([[point[0], point[1]]])
            input_label = np.array([1])

            print(f"[SAM] Predicting for click {idx + 1}: {point}")
            masks, scores, _ = self.predictor.predict(
                point_coords=input_point,
                point_labels=input_label,
                multimask_output=True
            )

            if masks is None or len(masks) == 0:
                raise RuntimeError("SAM returned no masks for point " + str(point))

            best_mask = self._select_best_mask(masks, scores)
            raw_masks.append(best_mask)
            print(f"[SAM] Selected mask for click {idx + 1}")

        channels = self._merge_masks_into_channels(raw_masks, click_points)

        # Partition masks by distance to click points to handle overlaps
        h, w = channels[0]["mask"].shape
        dist_fields = []
        for c in channels:
            cx, cy = c["click_points"][0]
            y_arr, x_arr = np.ogrid[:h, :w]
            dist_field = (x_arr - cx)**2 + (y_arr - cy)**2
            dist_fields.append(dist_field)
        
        dist_stack = np.stack(dist_fields, axis=0)
        closest_channel_map = np.argmin(dist_stack, axis=0)

        result = {
            "num_channels": len(channels),
            "channels": []
        }

        combined_mask = np.zeros((h, w), dtype=np.uint8)
        for idx, channel in enumerate(channels):
            # Apply partitioning: mask is only valid if it's the closest to its click
            channel["mask"] = channel["mask"] & (closest_channel_map == idx)
            
            rois = self._mask_to_rois(channel["mask"], subset_size, step_size)
            result["channels"].append({
                "id": idx,
                "click_points": channel["click_points"],
                "num_rois": len(rois["valid_rois"]),
                "rois": rois["valid_rois"]
            })
            
            pixel_value = (idx + 1) * 10
            combined_mask[channel["mask"]] = pixel_value

        return result, combined_mask

    def _mask_to_rois(self, mask, subset_size=21, step_size=10):
        """
        Convert binary mask to valid ROI center points

        A center is valid if the entire subset window fits inside the mask.
        Uses step_size to avoid too dense sampling.
        """
        h, w = mask.shape[:2]
        half = subset_size // 2

        foreground_y, foreground_x = np.where(mask > 0)

        if len(foreground_x) == 0:
            print("[WARNING] No foreground pixels in mask!")
            return {'valid_rois': [], 'invalid_rois': [], 'statistics': {}}

        min_x, max_x = int(np.min(foreground_x)), int(np.max(foreground_x))
        min_y, max_y = int(np.min(foreground_y)), int(np.max(foreground_y))

        print(f"[SAM] Foreground bounds: x=[{min_x}, {max_x}], y=[{min_y}, {max_y}]")

        valid_rois = []
        invalid_rois = []

        for y in range(min_y + half, max_y - half, step_size):
            for x in range(min_x + half, max_x - half, step_size):
                y_min, y_max = y - half, y + half
                x_min, x_max = x - half, x + half

                y_min = max(0, y_min)
                y_max = min(h, y_max)
                x_min = max(0, x_min)
                x_max = min(w, x_max)

                subset_mask = mask[y_min:y_max, x_min:x_max]
                foreground_ratio = np.sum(subset_mask > 0) / subset_mask.size

                if foreground_ratio > 0.9:
                    valid_rois.append((x, y))
                else:
                    invalid_rois.append((x, y))

        stats = {
            'total_candidates': len(valid_rois) + len(invalid_rois),
            'valid_rois': len(valid_rois),
            'invalid_rois': len(invalid_rois),
            'foreground_pixels': np.sum(mask > 0),
            'total_pixels': mask.size,
            'foreground_ratio': np.sum(mask > 0) / mask.size,
        }

        print(f"[SAM] ROI Extraction Stats:")
        print(f"  Valid ROIs: {stats['valid_rois']}")
        print(f"  Invalid ROIs: {stats['invalid_rois']}")
        print(f"  Foreground coverage: {stats['foreground_ratio']*100:.1f}%")

        return {
            'valid_rois': valid_rois,
            'invalid_rois': invalid_rois,
            'statistics': stats
        }

    def save_rois_to_file(self, rois_dict, output_path, verbose=False):
        """
        Save ROI centers to file in C++ compatible format

        Format:
            nRois
            x1 y1
            x2 y2
            ...
        """
        valid_rois = rois_dict['valid_rois']

        with open(output_path, 'w') as f:
            f.write(f"{len(valid_rois)}\n")
            for x, y in valid_rois:
                f.write(f"{x} {y}\n")

        print(f"[SAM] Saved {len(valid_rois)} ROIs to: {output_path}")

        if verbose:
            print(f"[SAM] ROI Statistics:")
            for key, val in rois_dict['statistics'].items():
                if isinstance(val, float):
                    print(f"  {key}: {val:.4f}")
                else:
                    print(f"  {key}: {val}")

    def save_mask(self, mask, output_path):
        """Save an encoded mask image for DIC ROI filtering."""
        cv2.imwrite(output_path, mask)
        print(f"[SAM] Saved mask to: {output_path}")

    def save_mask_visual(self, mask, output_path):
        """Save a colorful visualization of the mask for the user/supervisor."""
        h, w = mask.shape
        vis = np.zeros((h, w, 3), dtype=np.uint8)
        
        # Color mapping (BGR for OpenCV)
        colors = [
            (0, 0, 255),    # Red
            (0, 255, 0),    # Green
            (255, 0, 0),    # Blue
            (0, 255, 255),  # Yellow
            (255, 0, 255),  # Magenta
            (255, 255, 0),  # Cyan
            (128, 0, 255),  # Purple
            (0, 128, 255),  # Orange
        ]
        
        num_channels = np.max(mask) // 10
        for i in range(1, int(num_channels) + 1):
            val = i * 10
            color = colors[(i-1) % len(colors)]
            vis[mask == val] = color
            
        cv2.imwrite(output_path, vis)
        print(f"[SAM] Saved visualization mask to: {output_path}")

    def save_json(self, data, output_path):
        """Save channel JSON output."""
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"[SAM] Saved JSON output to: {output_path}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python sam2_roi_extractor.py <image_or_video_path> [output.json] [mask.png] [subset_size] [step_size]")
        print("If the input path is a video file, the first frame will be extracted and saved as first_frame.jpg.")
        print("If the second argument ends with .png, it will be treated as the mask output path.")
        sys.exit(1)

    image_path = sys.argv[1]
    output_json = "sam_channels.json"
    mask_path = "rois_mask.png"
    subset_size = 21
    step_size = 10

    if len(sys.argv) > 2:
        arg2 = sys.argv[2]
        if arg2.lower().endswith('.png'):
            mask_path = arg2
        else:
            output_json = arg2

    if len(sys.argv) > 3:
        arg3 = sys.argv[3]
        if arg3.lower().endswith('.png'):
            mask_path = arg3
        elif arg3.lower().endswith('.json'):
            output_json = arg3
        else:
            subset_size = int(arg3)

    if len(sys.argv) > 4:
        arg4 = sys.argv[4]
        if arg4.lower().endswith('.png'):
            mask_path = arg4
        elif arg4.lower().endswith('.json'):
            output_json = arg4
        else:
            step_size = int(arg4)

    if len(sys.argv) > 5:
        step_size = int(sys.argv[5])

    print(f"[SAM] Extracting ROI channels from: {image_path}")
    print(f"  Output JSON: {output_json}")
    print(f"  Output mask: {mask_path}")
    print(f"  Subset size: {subset_size}")
    print(f"  Step size: {step_size}")
    print()

    try:
        extractor = SAMROIExtractor(model_type="vit_b")
        result, combined_mask = extractor.extract_rois_from_image(
            image_path,
            subset_size=subset_size,
            step_size=step_size
        )

        extractor.save_json(result, output_json)
        extractor.save_mask(combined_mask, "rois_mask.png")
        
        # Generate visual mask path
        visual_path = "rois_mask_visual.png"
        extractor.save_mask_visual(combined_mask, visual_path)
        
        print(f"[SAM] SUCCESS: {result['num_channels']} channels saved")
        return 0

    except Exception as e:
        print(f"[ERROR] {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
