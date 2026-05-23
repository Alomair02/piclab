#!/usr/bin/env python3
import os, cv2, torch, numpy as np
from PIL import Image
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor

os.environ["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
os.environ["PYTORCH_HIP_ALLOC_CONF"] = "expandable_segments:True"

DEVICE             = "cuda" if torch.cuda.is_available() else "cpu"
PICS_FOLDER_PATH   = "meshhen"
OUTPUT_FOLDER      = "meshhen_out"
CHECKPOINT         = "sam_vit_h_4b8939.pth"
MODEL_TYPE         = "vit_h"
MAX_LONG_EDGE      = 1024    # resize before SAM — it won't see more than this anyway
SUPPORTED_EXT      = {".jpg",".jpeg",".png",".webp",".bmp",".tiff"}

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ── Load model once ────────────────────────────────────────────────────────────
print(f"Loading SAM ({MODEL_TYPE}) on {DEVICE}...")
sam = sam_model_registry[MODEL_TYPE](checkpoint=CHECKPOINT)
sam.to(DEVICE)

# Two tools available:
#   auto_gen  — finds ALL segments, no prompts needed (use for exploration)
#   predictor — point/box prompted, surgical precision (use once you know subject)
auto_gen  = SamAutomaticMaskGenerator(
    sam,
    points_per_side=16,          # lower = faster; 32 is default
    pred_iou_thresh=0.88,
    stability_score_thresh=0.92,
    min_mask_region_area=2000,   # ignore tiny noise segments
)
predictor = SamPredictor(sam)

def resize_for_sam(img_rgb):
    """Resize so longest edge = MAX_LONG_EDGE. SAM caps at 1024 internally anyway."""
    h, w = img_rgb.shape[:2]
    scale = MAX_LONG_EDGE / max(h, w)
    if scale >= 1.0:
        return img_rgb, 1.0
    nh, nw = int(h*scale), int(w*scale)
    return cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_AREA), scale

def colorize_masks(img_rgb, masks):
    """Draw all auto-detected masks as colored overlays, sorted by area."""
    overlay = img_rgb.copy().astype(np.float32)
    masks_sorted = sorted(masks, key=lambda m: m["area"], reverse=True)
    for i, m in enumerate(masks_sorted):
        color = np.array([
            (i * 67 + 30) % 256,
            (i * 113 + 80) % 256,
            (i * 179 + 130) % 256,
        ], dtype=np.float32)
        overlay[m["segmentation"]] = (
            overlay[m["segmentation"]] * 0.45 + color * 0.55
        )
        # Label each mask with its index and score
        ys, xs = np.where(m["segmentation"])
        if len(xs):
            cx, cy = int(xs.mean()), int(ys.mean())
            cv2.putText(overlay.astype(np.uint8), f"#{i} {m['predicted_iou']:.2f}",
                        (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
    return overlay.astype(np.uint8)

def process_image(img_path, stem):
    img_bgr = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    oh, ow  = img_rgb.shape[:2]

    # Resize for SAM
    small_rgb, scale = resize_for_sam(img_rgb)
    print(f"  SAM input size: {small_rgb.shape[1]}×{small_rgb.shape[0]}")

    # ── Mode A: Automatic (exploration) ───────────────────────────────────────
    masks = auto_gen.generate(small_rgb)
    print(f"  Found {len(masks)} segments")

    vis = colorize_masks(small_rgb, masks)
    cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"{stem}_masks.jpg"),
                cv2.cvtColor(vis, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 90])

    # Save each mask as a separate PNG (scaled back to original res) for inspection
    for i, m in enumerate(sorted(masks, key=lambda x: x["area"], reverse=True)):
        mask_small = m["segmentation"].astype(np.uint8) * 255
        mask_full  = cv2.resize(mask_small, (ow, oh), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"{stem}_seg{i:02d}.png"), mask_full)

    # ── Mode B: Point-prompted (once you know the subject) ────────────────────
    # Uncomment and set your fg/bg points at the SMALL image scale
    # (multiply your full-res coords by `scale`)
    #
    # predictor.set_image(small_rgb)
    # fg = np.array([[int(3600*scale), int(1350*scale)],
    #                [int(3550*scale), int(2000*scale)]])
    # bg = np.array([[int(500*scale),  int(2000*scale)],
    #                [int(6500*scale), int(2000*scale)]])
    # coords  = np.vstack([fg, bg])
    # labels  = np.array([1,1, 0,0])
    # masks_p, scores_p, _ = predictor.predict(coords, labels, multimask_output=True)
    # best = masks_p[np.argmax(scores_p)].astype(np.uint8)
    # mask_full = cv2.resize(best*255, (ow,oh), interpolation=cv2.INTER_NEAREST)
    # cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"{stem}_prompted_mask.png"), mask_full)

    torch.cuda.empty_cache()

# ── Main loop ──────────────────────────────────────────────────────────────────
for fname in sorted(os.listdir(PICS_FOLDER_PATH)):
    ext = os.path.splitext(fname)[1].lower()
    if ext not in SUPPORTED_EXT:
        continue
    path = os.path.join(PICS_FOLDER_PATH, fname)
    stem = os.path.splitext(fname)[0]
    print(f"\nProcessing: {fname}")
    process_image(path, stem)

print(f"\nDone. Outputs in '{OUTPUT_FOLDER}/'")
print("Check *_masks.jpg for the colorized overview.")
print("Individual segment PNGs are numbered by area (seg00 = largest).")