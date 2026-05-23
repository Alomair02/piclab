import os
import warnings
warnings.filterwarnings("ignore")  # suppress torchvision deprecation noise

import torch
from pathlib import Path
from PIL import Image
import requests
from tqdm import tqdm
torch.cuda.set_per_process_memory_fraction(0.75)

PICS_DIR = Path("pics")
WEIGHTS_DIR = Path("weights")
OUTPUT_DIR = Path("output")
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}

MODELS = {
    "RealESRGAN_x4plus": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "filename": "RealESRGAN_x4plus.pth",
    },
    "GFPGANv1.4": {
        "url": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth",
        "filename": "GFPGANv1.4.pth",
    },
}

def download_weights():
    WEIGHTS_DIR.mkdir(exist_ok=True)
    for name, info in MODELS.items():
        dest = WEIGHTS_DIR / info["filename"]
        if dest.exists():
            print(f"[✓] {name} already downloaded")
            continue
        print(f"[↓] Downloading {name}...")
        response = requests.get(info["url"], stream=True)
        total = int(response.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as bar:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                bar.update(len(chunk))
        print(f"[✓] Saved to {dest}")

def extract_pics(directory: Path = PICS_DIR) -> list[Path]:
    return [
        p for p in directory.rglob("*")
        if p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

def print_vram():
    allocated = torch.cuda.memory_allocated() / 1024**2
    reserved  = torch.cuda.memory_reserved()  / 1024**2
    print(f"  VRAM — allocated: {allocated:.0f}MB | reserved: {reserved:.0f}MB")

def build_pipeline():
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer
    from gfpgan import GFPGANer

    print("[→] Loading Real-ESRGAN...")
    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                    num_block=23, num_grow_ch=32, scale=4)
    bg_upsampler = RealESRGANer(
        scale=4,
        model_path=str(WEIGHTS_DIR / "RealESRGAN_x4plus.pth"),
        model=model,
        tile=256,        # process in 512px tiles — limits peak VRAM
        tile_pad=10,
        pre_pad=0,
        half=True,       # fp16 now works with the gfx override
        device="cuda",
    )
    print_vram()

    print("[→] Loading GFPGAN...")
    restorer = GFPGANer(
        model_path=str(WEIGHTS_DIR / "GFPGANv1.4.pth"),
        upscale=4,
        arch="clean",
        channel_multiplier=2,
        bg_upsampler=bg_upsampler,
        device="cuda",
    )
    print("[→] Moving face detector to CPU (saves ~1.5GB VRAM)...")
    restorer.face_helper.face_det = restorer.face_helper.face_det.to("cpu")
    restorer.face_helper.face_det.device = torch.device("cpu")
    restorer.face_helper.face_det.mean_tensor = \
        restorer.face_helper.face_det.mean_tensor.to("cpu")
    torch.cuda.empty_cache()
    print_vram()

    return restorer

def upscale(image_path: Path, restorer, fidelity: float = 0.5, max_input_size: int = 1500) -> Path:
    import cv2
    OUTPUT_DIR.mkdir(exist_ok=True)

    print(f"  [→] Reading image...")
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    print(f"  [i] Original size: {w}x{h}")

    # Downscale input if too large — 1500px is sweet spot for 8GB VRAM
    if max(h, w) > max_input_size:
        scale = max_input_size / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        print(f"  [i] Resized to: {new_w}x{new_h} (then x4 → {new_w*4}x{new_h*4})")
    else:
        print(f"  [i] Output will be: {w*4}x{h*4}")

    print(f"  [→] Running pipeline...")
    torch.cuda.empty_cache()

    try:
        _, _, output = restorer.enhance(
            img,
            has_aligned=False,
            only_center_face=False,
            paste_back=True,
            weight=fidelity,
        )
    except torch.cuda.OutOfMemoryError:
        print(f"  [!] OOM — shrinking input further and retrying...")
        torch.cuda.empty_cache()
        scale = 0.5
        img = cv2.resize(img, (int(img.shape[1]*scale), int(img.shape[0]*scale)),
                         interpolation=cv2.INTER_LANCZOS4)
        print(f"  [i] Retrying at: {img.shape[1]}x{img.shape[0]}")
        _, _, output = restorer.enhance(
            img,
            has_aligned=False,
            only_center_face=False,
            paste_back=True,
            weight=fidelity,
        )

    out_path = OUTPUT_DIR / f"{image_path.stem}_upscaled.png"
    cv2.imwrite(str(out_path), output)
    print(f"  [✓] Saved: {out_path}")
    print_vram()
    torch.cuda.empty_cache()
    return out_path

if __name__ == "__main__":
    print(f"[i] GPU: {torch.cuda.get_device_name(0)}")
    total_vram = torch.cuda.get_device_properties(0).total_memory / 1024**2
    print(f"[i] Total VRAM: {total_vram:.0f}MB")

    # Limit PyTorch to 80% of VRAM — leaves headroom for other processes
    torch.cuda.set_per_process_memory_fraction(0.80)

    download_weights()

    pics = extract_pics()
    print(f"[i] Found {len(pics)} images")

    if not pics:
        print("[!] No images found in pics/. Add some and retry.")
    else:
        restorer = build_pipeline()

        for i, pic in enumerate(tqdm(pics, desc="Processing images")):
            print(f"\n[{i+1}/{len(pics)}] {pic.name}")
            try:
                out = upscale(pic, restorer, fidelity=0.5)
            except torch.cuda.OutOfMemoryError:
                print(f"  [!] OOM on {pic.name} — retrying with larger tile split")
                torch.cuda.empty_cache()
                # Will still use the same restorer but empty_cache helps
                out = upscale(pic, restorer, fidelity=0.5)

        print(f"\n[✓] Done. Results in {OUTPUT_DIR}/")