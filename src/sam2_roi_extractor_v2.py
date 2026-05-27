#!/usr/bin/env python3
"""
SAM2 ROI Extractor for Multi-Channel CUDA DIC
Upgraded to use SAM2 VideoPredictor for native temporal tracking.

Correct SAM2 API usage:
  - build_sam2_video_predictor(config_file, ckpt_path, device)
  - predictor.init_state(video_path=frames_directory)
  - predictor.add_new_points_or_box(inference_state, frame_idx, obj_id, points, labels)
  - predictor.propagate_in_video(inference_state)  # generator
"""

import sys
import os
import json
import tempfile
import shutil
import numpy as np
import cv2
from pathlib import Path
import torch

from sam2.build_sam import build_sam2, build_sam2_video_predictor
from sam2.sam2_image_predictor import SAM2ImagePredictor

# --- Model config mapping ---
# Maps user-friendly names to the config YAML shipped with the sam2 package.
MODEL_CONFIG_MAP = {
    "hiera_tiny":  "configs/sam2.1/sam2.1_hiera_t.yaml",
    "hiera_small": "configs/sam2.1/sam2.1_hiera_s.yaml",
    "hiera_base":  "configs/sam2.1/sam2.1_hiera_b+.yaml",
    "hiera_large": "configs/sam2.1/sam2.1_hiera_l.yaml",
}

# Default checkpoint directory
DEFAULT_CKPT_DIR = "/home/madhav/Desktop/cuda-dic/checkpoints"

# Maps model type to expected checkpoint filename
MODEL_CKPT_MAP = {
    "hiera_tiny":  "sam2.1_hiera_tiny.pt",
    "hiera_small": "sam2.1_hiera_small.pt",
    "hiera_base":  "sam2.1_hiera_base_plus.pt",
    "hiera_large": "sam2.1_hiera_large.pt",
}


class SAM2ROIExtractor:
    """ROI Extractor using SAM2 (Segment Anything Model 2)"""

    def __init__(self, model_type="hiera_small", checkpoint_path=None, device="cuda"):
        """
        Initialize SAM2 model.

        Args:
            model_type: SAM2 model variant ("hiera_tiny", "hiera_small", "hiera_base", "hiera_large")
            checkpoint_path: Path to SAM2 checkpoint (if None, auto-detected from model_type)
            device: "cuda" or "cpu"
        """
        self.device = device
        self.model_type = model_type

        # Resolve config file
        if model_type not in MODEL_CONFIG_MAP:
            raise ValueError(f"Unknown model_type '{model_type}'. Choose from: {list(MODEL_CONFIG_MAP.keys())}")
        config_file = MODEL_CONFIG_MAP[model_type]

        # Resolve checkpoint path
        if checkpoint_path is None:
            ckpt_name = MODEL_CKPT_MAP[model_type]
            checkpoint_path = os.path.join(DEFAULT_CKPT_DIR, ckpt_name)

        print(f"[SAM2] Initializing {model_type} on {device}")
        print(f"[SAM2]   Config : {config_file}")
        print(f"[SAM2]   Ckpt   : {checkpoint_path}")

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"SAM2 checkpoint not found: {checkpoint_path}\n"
                f"Download it from https://github.com/facebookresearch/segment-anything-2"
            )

        # Build video predictor (also usable as base model for image predictor)
        self.video_predictor = build_sam2_video_predictor(
            config_file,
            checkpoint_path,
            device=device,
        )

        # Build a separate image predictor from the same base model
        sam2_model = build_sam2(config_file, checkpoint_path, device=device)
        self.image_predictor = SAM2ImagePredictor(sam2_model)

        print(f"[SAM2] Model initialized successfully")
        self.points = []

    # ------------------------------------------------------------------ #
    #  Image loading helpers
    # ------------------------------------------------------------------ #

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

        print(f"[SAM2] Extracted first frame from video and saved to: {output_jpg}")
        return frame

    def _load_image(self, image_path):
        """Load a BGR image, first frame from video, or first image from a folder."""
        import glob

        # 1. Check if it's a directory
        if os.path.isdir(image_path):
            print(f"[SAM2] Path is a directory, searching for images in: {image_path}")
            exts = ['*.jpg', '*.jpeg', '*.png', '*.tif', '*.tiff', '*.bmp']
            image_files = []
            for ext in exts:
                image_files.extend(glob.glob(os.path.join(image_path, ext)))
                image_files.extend(glob.glob(os.path.join(image_path, ext.upper())))

            if not image_files:
                raise IOError(f"No images found in directory: {image_path}")

            image_files.sort()
            image_path = image_files[0]
            print(f"[SAM2] Using first image found: {image_path}")

        # 2. Try loading as a direct image
        image_bgr = cv2.imread(image_path)

        # 3. Fallback to video frame extraction
        if image_bgr is None:
            print(f"[SAM2] Direct image load failed, attempting video frame extraction...")
            image_bgr = self._save_first_frame_from_video(image_path, output_jpg="first_frame.jpg")

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w = image_rgb.shape[:2]
        print(f"[SAM2] Image loaded: {w}x{h}")
        return image_bgr, image_rgb

    @staticmethod
    def _extract_video_frames(video_path, output_dir, max_frames=None):
        """Extract video frames as numbered JPEGs (required by SAM2 init_state)."""
        os.makedirs(output_dir, exist_ok=True)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames is not None:
            total = min(total, max_frames)

        print(f"[SAM2] Extracting {total} frames to {output_dir} ...")
        for i in range(total):
            ret, frame = cap.read()
            if not ret:
                break
            cv2.imwrite(os.path.join(output_dir, f"{i:05d}.jpg"), frame)

        cap.release()
        print(f"[SAM2] Extracted {i + 1} frames")
        return i + 1

    # ------------------------------------------------------------------ #
    #  Interactive point selection
    # ------------------------------------------------------------------ #

    def _select_points(self, image_bgr, max_points=40):
        """
        Open an OpenCV window and let the user click points.
        - Click: Add point to current object
        - 'n': Start a new object (channel)
        - 'u': Undo last click
        - Enter: Confirm and start tracking
        - ESC: Cancel
        """
        self.points = [] # List of (x, y, obj_id)
        current_obj_id = 0
        window_name = "SAM2 ROI Selector"

        def mouse_cb(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                self.points.append((x, y, current_obj_id))
                print(f"[SAM2] Obj {current_obj_id} Point {len([p for p in self.points if p[2] == current_obj_id])}: ({x}, {y})")

        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window_name, mouse_cb)

        while True:
            display = image_bgr.copy()

            for x, y, obj_id in self.points:
                colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0),
                          (0, 255, 255), (255, 0, 255), (255, 255, 0)]
                color = colors[obj_id % len(colors)]
                cv2.circle(display, (x, y), 8, color, -1)

            cv2.putText(display,
                        f"Obj: {current_obj_id} | Clicks: {len(self.points)} | 'n': Next Obj | Enter: Start",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.imshow(window_name, display)
            key = cv2.waitKey(50) & 0xFF

            if key in (13, 10): # Enter
                break
            if key == 27: # ESC
                self.points = []
                break
            if key == ord('n') or key == ord('N'):
                current_obj_id += 1
                print(f"[SAM2] Started new object: {current_obj_id}")
            if key in (ord('u'), ord('U'), 8): # Undo
                if self.points:
                    self.points.pop()
            if len(self.points) >= max_points:
                break

        cv2.destroyWindow(window_name)
        print(f"[SAM2] Selected {len(self.points)} points across {current_obj_id + 1} objects")
        return self.points

    # ------------------------------------------------------------------ #
    #  Mask selection / merging helpers
    # ------------------------------------------------------------------ #

    def _select_best_mask(self, masks, scores, score_tol=0.05):
        """Select the best SAM2 mask by score, with area fallback when scores are similar."""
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

    def _merge_masks_into_channels(self, raw_masks, click_points):
        """Each click = one channel (no merging)."""
        groups = []
        for mask, point in zip(raw_masks, click_points):
            groups.append({
                "mask": mask.astype(bool),
                "click_points": [point]
            })
        return groups

    # ------------------------------------------------------------------ #
    #  Image-mode extraction  (backward compatible)
    # ------------------------------------------------------------------ #

    def extract_rois_from_image(self, image_path, subset_size=21, step_size=10):
        """
        Extract ROI centers from image using SAM2 and channel merging.
        Returns a JSON-friendly channels structure.
        """
        image_bgr, image_rgb = self._load_image(image_path)
        all_points = self._select_points(image_bgr)
        if len(all_points) == 0:
            print("[SAM2] No click points selected.")
            empty_mask = np.zeros((image_rgb.shape[0], image_rgb.shape[1]), dtype=np.uint8)
            return {"num_channels": 0, "channels": []}, empty_mask

        # Set image for SAM2 image predictor
        self.image_predictor.set_image(image_rgb)

        # Group points by object ID
        obj_ids = sorted(list(set(p[2] for p in all_points)))
        raw_masks = []
        
        for obj_id in obj_ids:
            pts = np.array([[p[0], p[1]] for p in all_points if p[2] == obj_id])
            lbls = np.array([1] * len(pts))

            print(f"[SAM2] Predicting for Object {obj_id} with {len(pts)} points")
            masks, scores, _ = self.image_predictor.predict(
                point_coords=pts,
                point_labels=lbls,
                multimask_output=True
            )

            if masks is None or len(masks) == 0:
                raise RuntimeError(f"SAM2 returned no masks for object {obj_id}")

            best_mask = self._select_best_mask(masks, scores)
            raw_masks.append(best_mask)
            print(f"[SAM2] Selected mask for Object {obj_id}")

        result = {
            "num_channels": len(raw_masks),
            "channels": []
        }

        h, w = raw_masks[0].shape
        combined_mask = np.zeros((h, w), dtype=np.uint8)
        
        for idx, mask in enumerate(raw_masks):
            rois = self._mask_to_rois(mask, subset_size, step_size)
            result["channels"].append({
                "id": idx,
                "num_rois": len(rois["valid_rois"]),
                "rois": rois["valid_rois"]
            })
            
            pixel_value = (idx + 1) * 10
            combined_mask[mask] = pixel_value

        return result, combined_mask

    # ------------------------------------------------------------------ #
    #  Video-mode extraction  (NEW — SAM2 VideoPredictor)
    # ------------------------------------------------------------------ #

    def extract_rois_from_video(self, video_path, subset_size=21, step_size=10,
                                max_frames=None):
        """
        Extract ROI masks across an entire video using SAM2VideoPredictor.
        """
        # --- 1. Extract frames to a temp dir ---
        frames_dir = os.path.join(os.path.dirname(video_path) or ".", "_sam2_frames")
        num_frames = self._extract_video_frames(video_path, frames_dir, max_frames)

        # --- 2. Read first frame for point selection ---
        first_frame_path = os.path.join(frames_dir, "00000.jpg")
        first_frame_bgr = cv2.imread(first_frame_path)
        if first_frame_bgr is None:
            raise ValueError("Cannot read extracted first frame")

        h, w = first_frame_bgr.shape[:2]

        # --- 3. User clicks on first frame ---
        all_points = self._select_points(first_frame_bgr, max_points=40)
        if len(all_points) == 0:
            print("[SAM2] No click points selected.")
            empty = np.zeros((h, w), dtype=np.uint8)
            return [], {"num_channels": 0, "channels": []}, empty

        # --- 4. Initialize SAM2 video state ---
        # FIX OOM: Enable CPU offloading for limited VRAM
        print(f"[SAM2] Initializing video state with CPU offloading...")
        inference_state = self.video_predictor.init_state(
            video_path=frames_dir,
            offload_video_to_cpu=True,
            offload_state_to_cpu=True
        )

        # --- 5. Add prompts for each object on frame 0 ---
        obj_ids = sorted(list(set(p[2] for p in all_points)))
        for obj_id in obj_ids:
            pts = np.array([[p[0], p[1]] for p in all_points if p[2] == obj_id], dtype=np.float32)
            lbls = np.array([1] * len(pts), dtype=np.int32)
            
            print(f"[SAM2] Adding Object {obj_id} with {len(pts)} points to frame 0")
            self.video_predictor.add_new_points_or_box(
                inference_state=inference_state,
                frame_idx=0,
                obj_id=obj_id,
                points=pts,
                labels=lbls,
            )

        # --- 6. Propagate through entire video ---
        print(f"[SAM2] Propagating masks through {num_frames} frames ...")
        video_segments = {}  # frame_idx -> {obj_id: bool_mask}

        for out_frame_idx, out_obj_ids, out_mask_logits in self.video_predictor.propagate_in_video(
            inference_state
        ):
            video_segments[out_frame_idx] = {
                int(out_obj_ids[i]): (out_mask_logits[i] > 0.0).squeeze().cpu().numpy()
                for i in range(len(out_obj_ids))
            }

        print(f"[SAM2] Propagation complete — got masks for {len(video_segments)} frames")

        # --- 7. Build masks_sequence (ordered list) ---
        masks_sequence = []
        for frame_idx in sorted(video_segments.keys()):
            masks_sequence.append(video_segments[frame_idx])

        # --- 8. Build result from frame 0 ---
        frame0_masks = video_segments.get(0, {})
        combined_mask = np.zeros((h, w), dtype=np.uint8)
        channels = []

        # Find unique objects from clicks to build channels
        for obj_id in obj_ids:
            mask = frame0_masks.get(obj_id, np.zeros((h, w), dtype=bool))
            rois = self._mask_to_rois(mask, subset_size, step_size)
            
            # Find the first point that belongs to this object for the JSON metadata
            first_pt = [p for p in all_points if p[2] == obj_id][0]
            
            channels.append({
                "id": obj_id,
                "click_points": [(first_pt[0], first_pt[1])],
                "num_rois": len(rois["valid_rois"]),
                "rois": rois["valid_rois"]
            })
            pixel_value = (obj_id + 1) * 10
            combined_mask[mask] = pixel_value

        result = {"num_channels": len(channels), "channels": channels}

        # Reset predictor state
        self.video_predictor.reset_state(inference_state)

        return masks_sequence, result, combined_mask

    # ------------------------------------------------------------------ #
    #  ROI grid from mask
    # ------------------------------------------------------------------ #

    def _mask_to_rois(self, mask, subset_size=21, step_size=10):
        """Convert binary mask to valid ROI center points."""
        h, w = mask.shape[:2]
        half = subset_size // 2

        foreground_y, foreground_x = np.where(mask > 0)

        if len(foreground_x) == 0:
            print("[WARNING] No foreground pixels in mask!")
            return {'valid_rois': [], 'invalid_rois': [], 'statistics': {}}

        min_x, max_x = int(np.min(foreground_x)), int(np.max(foreground_x))
        min_y, max_y = int(np.min(foreground_y)), int(np.max(foreground_y))

        print(f"[SAM2] Foreground bounds: x=[{min_x}, {max_x}], y=[{min_y}, {max_y}]")

        valid_rois = []
        invalid_rois = []

        for y in range(min_y + half, max_y - half, step_size):
            for x in range(min_x + half, max_x - half, step_size):
                y_min = max(0, y - half)
                y_max = min(h, y + half)
                x_min = max(0, x - half)
                x_max = min(w, x + half)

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
            'foreground_pixels': int(np.sum(mask > 0)),
            'total_pixels': int(mask.size),
            'foreground_ratio': float(np.sum(mask > 0) / mask.size),
        }

        print(f"[SAM2] ROI Extraction Stats:")
        print(f"  Valid ROIs: {stats['valid_rois']}")
        print(f"  Invalid ROIs: {stats['invalid_rois']}")
        print(f"  Foreground coverage: {stats['foreground_ratio']*100:.1f}%")

        return {'valid_rois': valid_rois, 'invalid_rois': invalid_rois, 'statistics': stats}

    # ------------------------------------------------------------------ #
    #  Output helpers
    # ------------------------------------------------------------------ #

    def save_mask(self, mask, output_path):
        """Save an encoded mask image for DIC ROI filtering."""
        cv2.imwrite(output_path, mask)
        print(f"[SAM2] Saved mask to: {output_path}")

    def save_mask_visual(self, mask, output_path):
        """Save a colorful visualization of the mask."""
        h, w = mask.shape
        vis = np.zeros((h, w, 3), dtype=np.uint8)

        colors = [
            (0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255),
            (255, 0, 255), (255, 255, 0), (128, 0, 255), (0, 128, 255),
        ]

        num_channels = np.max(mask) // 10
        for i in range(1, int(num_channels) + 1):
            val = i * 10
            color = colors[(i - 1) % len(colors)]
            vis[mask == val] = color

        cv2.imwrite(output_path, vis)
        print(f"[SAM2] Saved visualization mask to: {output_path}")

    def save_json(self, data, output_path):
        """Save channel JSON output."""
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"[SAM2] Saved JSON output to: {output_path}")

    def save_masks_sequence(self, masks_sequence, output_dir):
        """Save mask sequence from video to individual PNG files.

        masks_sequence: list of dict[obj_id -> bool_mask]
        """
        os.makedirs(output_dir, exist_ok=True)

        for frame_idx, obj_masks in enumerate(masks_sequence):
            if not obj_masks:
                continue
            # Get shape from first mask
            first_mask = next(iter(obj_masks.values()))
            h, w = first_mask.shape[:2]
            combined = np.zeros((h, w), dtype=np.uint8)

            for obj_id, mask in obj_masks.items():
                pixel_value = (obj_id + 1) * 10
                combined[mask > 0] = pixel_value

            output_path = os.path.join(output_dir, f"mask_frame_{frame_idx:04d}.png")
            cv2.imwrite(output_path, combined)

        print(f"[SAM2] Saved {len(masks_sequence)} mask frames to: {output_dir}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python sam2_roi_extractor_v2.py <image_or_video_path> [output.json] [mask.png] [subset_size] [step_size]")
        print("If the input is a video file, SAM2 will track ROIs across frames.")
        print("If the input is an image, only frame 0 analysis is performed.")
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

    print(f"[SAM2] Extracting ROI channels from: {image_path}")
    print(f"  Output JSON: {output_json}")
    print(f"  Output mask: {mask_path}")
    print(f"  Subset size: {subset_size}")
    print(f"  Step size: {step_size}")
    print()

    try:
        extractor = SAM2ROIExtractor(model_type="hiera_small")

        # Detect video vs image — includes .mpg
        VIDEO_EXTS = ('.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.mpg', '.mpeg', '.webm')
        is_video = image_path.lower().endswith(VIDEO_EXTS)

        if is_video:
            print("[SAM2] Video input detected — using VideoPredictor for temporal tracking")
            masks_sequence, result, combined_mask = extractor.extract_rois_from_video(
                image_path,
                subset_size=subset_size,
                step_size=step_size
            )
            # Save mask sequence
            extractor.save_masks_sequence(masks_sequence, "masks_sequence")
        else:
            print("[SAM2] Image input detected — using ImagePredictor")
            result, combined_mask = extractor.extract_rois_from_image(
                image_path,
                subset_size=subset_size,
                step_size=step_size
            )

        extractor.save_json(result, output_json)
        extractor.save_mask(combined_mask, mask_path)
        extractor.save_mask_visual(combined_mask, "rois_mask_visual.png")

        print(f"[SAM2] SUCCESS: {result['num_channels']} channels saved")
        return 0

    except Exception as e:
        print(f"[ERROR] {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
