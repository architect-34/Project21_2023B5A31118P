"""
FGSF-Net Live Demo — DIP Project 21 Presentation
Avi Dubey (2023B5A31118P)

Shows the full pipeline on real images:
  1. Original face image
  2. Haar DWT subbands (frequency decomposition)
  3. FAM saliency map overlay
  4. Final prediction with confidence

Usage:
    python live_demo.py                    # runs on 8 pre-selected samples
    python live_demo.py --image path.jpg   # single image
    python live_demo.py --interactive      # pick images from test set interactively
"""

import sys, os, argparse, random
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
from torchvision import transforms
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fgsf.models import FGSFNet
from fgsf.haar import HaarDWT2D

# ── paths ──────────────────────────────────────────────────────────────
CHECKPOINT = r"D:\runs_ffpp\run1v3_full\best.pt"
TEST_DIR   = r"D:\ffpp_data\dataset_processed_split\test"
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

MEAN = torch.tensor([0.485, 0.456, 0.406])
STD  = torch.tensor([0.229, 0.224, 0.225])

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN.tolist(), STD.tolist()),
])

CATEGORIES = {
    "Real": 0,
    "Deepfakes": 1,
    "Face2Face": 1,
    "FaceSwap": 1,
    "NeuralTextures": 1,
}


def detect_and_crop_face(img_path, margin=0.3, jpeg_quality=30):
    """Detect face in an arbitrary image and preprocess to match FF++ C23.

    Pipeline: MTCNN face detect -> 1.3x margin crop -> JPEG re-compress at Q=30
    (matches the compression-artifact profile of H.264 QP=23 video frames).
    Falls back to OpenCV Haar cascade if MTCNN unavailable.
    """
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]
    box = None

    # Try MTCNN first (more accurate)
    try:
        from facenet_pytorch import MTCNN
        detector = MTCNN(keep_all=False, device='cpu')
        boxes, _ = detector.detect(Image.fromarray(img_rgb))
        if boxes is not None and len(boxes) > 0:
            box = boxes[0]  # x1, y1, x2, y2
    except Exception:
        pass

    # Fallback: OpenCV Haar cascade
    if box is None:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
        if len(faces) > 0:
            fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            box = [fx, fy, fx + fw, fy + fh]

    if box is None:
        print("  [!] No face detected -- using center crop.")
        img_pil = Image.fromarray(img_rgb)
        s = min(w, h)
        left = (w - s) // 2
        top = (h - s) // 2
        crop_pil = img_pil.crop((left, top, left + s, top + s))
    else:
        # Expand bounding box by margin (FF++ uses ~1.3x)
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        side = max(bw, bh) * (1 + margin)
        x1 = max(0, int(cx - side / 2))
        y1 = max(0, int(cy - side / 2))
        x2 = min(w, int(cx + side / 2))
        y2 = min(h, int(cy + side / 2))
        crop = img_rgb[y1:y2, x1:x2]
        print(f"  [OK] Face detected: ({x1},{y1})-({x2},{y2}), crop {crop.shape[1]}x{crop.shape[0]}")
        crop_pil = Image.fromarray(crop)

    # JPEG re-compression to match FF++ C23 compression profile
    crop_bgr = cv2.cvtColor(np.array(crop_pil), cv2.COLOR_RGB2BGR)
    _, buf = cv2.imencode('.jpg', crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    recompressed = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    print(f"  [OK] JPEG re-compressed at Q={jpeg_quality} (matching C23 artifact profile)")
    return Image.fromarray(cv2.cvtColor(recompressed, cv2.COLOR_BGR2RGB))


def load_model():
    print(f"Loading FGSF-Net from {CHECKPOINT} ...")
    model = FGSFNet(
        mode='full', freq_bands='high+low', sym_mode='paper',
        sym_weight=0.1, grad_ckpt=False,
    )
    ckpt = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    state = ckpt.get('model', ckpt)
    model.load_state_dict(state, strict=False)
    model = model.to(DEVICE).eval()
    print(f"Model loaded on {DEVICE}.\n")
    return model


def get_sample_images(n_per_category=2):
    """Pick n random images from each test category."""
    samples = []
    for cat in ["Real", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]:
        cat_dir = os.path.join(TEST_DIR, cat)
        if not os.path.isdir(cat_dir):
            continue
        files = [f for f in os.listdir(cat_dir) if f.endswith('.jpg')]
        chosen = random.sample(files, min(n_per_category, len(files)))
        for f in chosen:
            samples.append((os.path.join(cat_dir, f), cat))
    return samples


def process_image(model, img_path, crop_face=False):
    """Run the full pipeline on one image, returning all intermediates."""
    if crop_face:
        img_pil = detect_and_crop_face(img_path)
    else:
        img_pil = Image.open(img_path).convert("RGB")
    img_np = np.array(img_pil.resize((224, 224)))

    x = TRANSFORM(img_pil).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        # 1. Haar DWT subbands
        haar = HaarDWT2D().to(DEVICE)
        bands = haar(x)

        # 2. Full forward pass to get logits
        logits, aux = model(x)
        probs = torch.softmax(logits, dim=1)[0]
        pred_class = probs.argmax().item()
        confidence = probs[pred_class].item()

        # 3. FAM saliency map
        saliency = model.fam(x)  # (1, 1, 56, 56)
        saliency_np = saliency[0, 0].cpu().numpy()

    # Denormalize DWT bands for display
    def to_display(t):
        """Take a (1,3,H,W) tensor, denormalize, return (H,W,3) uint8."""
        t = t[0].cpu()
        for c in range(3):
            t[c] = t[c] * STD[c] + MEAN[c]
        return t.permute(1, 2, 0).clamp(0, 1).numpy()

    def band_to_gray(t):
        """Take a (1,3,H,W) band tensor, return (H,W) normalized for display."""
        t = t[0].cpu().mean(dim=0)  # average across channels
        t = (t - t.min()) / (t.max() - t.min() + 1e-8)
        return t.numpy()

    dwt_display = {
        'LL (approx)': band_to_gray(bands['L2']),
        'LH (horiz)': band_to_gray(bands['H1']),
        'HL (vert)': band_to_gray(bands['V1']),
        'HH (diag)': band_to_gray(bands['D1']),
    }

    result = {
        'img_np': img_np,
        'dwt': dwt_display,
        'saliency': saliency_np,
        'pred': 'FAKE' if pred_class == 1 else 'REAL',
        'confidence': confidence,
        'prob_real': probs[0].item(),
        'prob_fake': probs[1].item(),
    }
    return result


def show_single_image(model, img_path, category=None, fig_num=1, crop_face=False):
    """Display the full pipeline visualization for one image."""
    result = process_image(model, img_path, crop_face=crop_face)

    fig = plt.figure(fig_num, figsize=(16, 8))
    fig.clf()
    fig.patch.set_facecolor('#1a1a2e')

    gs = gridspec.GridSpec(2, 5, figure=fig, hspace=0.35, wspace=0.3)

    # Row 1: Original | 4 DWT subbands
    ax_orig = fig.add_subplot(gs[0, 0])
    ax_orig.imshow(result['img_np'])
    title_color = '#00ff88' if result['pred'] == 'REAL' else '#ff4444'
    gt_str = f"  (GT: {category})" if category else ""
    ax_orig.set_title(f"Input{gt_str}", color='white', fontsize=11, fontweight='bold')
    ax_orig.axis('off')

    for i, (name, band_img) in enumerate(result['dwt'].items()):
        ax = fig.add_subplot(gs[0, i + 1])
        ax.imshow(band_img, cmap='hot')
        ax.set_title(name, color='#aaaaaa', fontsize=10)
        ax.axis('off')

    # Row 2: Saliency overlay | Prediction bar
    ax_sal = fig.add_subplot(gs[1, 0:2])
    ax_sal.imshow(result['img_np'])
    sal_resized = np.array(Image.fromarray(
        (result['saliency'] * 255).astype(np.uint8)
    ).resize((224, 224), Image.BILINEAR)) / 255.0
    ax_sal.imshow(sal_resized, cmap='jet', alpha=0.5)
    ax_sal.set_title("FAM Saliency Overlay", color='white', fontsize=11, fontweight='bold')
    ax_sal.axis('off')

    # Prediction result
    ax_pred = fig.add_subplot(gs[1, 2:5])
    ax_pred.set_facecolor('#1a1a2e')
    ax_pred.set_xlim(0, 1)
    ax_pred.set_ylim(-0.5, 1.5)

    # Bar chart for probabilities
    bars = ax_pred.barh(
        [0, 1],
        [result['prob_fake'], result['prob_real']],
        color=['#ff4444', '#00ff88'],
        height=0.5,
        edgecolor='white',
        linewidth=0.5,
    )
    ax_pred.set_yticks([0, 1])
    ax_pred.set_yticklabels(['FAKE', 'REAL'], color='white', fontsize=14, fontweight='bold')
    ax_pred.set_xlabel('Probability', color='white', fontsize=11)
    ax_pred.tick_params(colors='white')
    for spine in ax_pred.spines.values():
        spine.set_color('#444444')

    # Add value labels on bars
    for bar, val in zip(bars, [result['prob_fake'], result['prob_real']]):
        ax_pred.text(
            bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}", va='center', color='white', fontsize=13, fontweight='bold',
        )

    verdict = result['pred']
    conf = result['confidence']
    ax_pred.set_title(
        f"Prediction: {verdict}  ({conf:.1%} confidence)",
        color=title_color, fontsize=14, fontweight='bold', pad=15,
    )

    fig.suptitle(
        "FGSF-Net: Forgery-Aware Guided Spatial-Frequency Feature Fusion",
        color='white', fontsize=14, fontweight='bold', y=0.98,
    )

    plt.draw()
    plt.pause(0.01)
    return fig


def run_batch_demo(model, samples):
    """Show all samples one by one, press any key to advance."""
    print(f"Showing {len(samples)} images. Close window or press Q to quit.\n")
    print("Controls:")
    print("  SPACE / RIGHT ARROW  → next image")
    print("  LEFT ARROW           → previous image")
    print("  Q / ESC              → quit\n")

    idx = [0]  # mutable for closure

    def on_key(event):
        if event.key in ('q', 'escape'):
            plt.close('all')
            return
        if event.key in (' ', 'right'):
            idx[0] = min(idx[0] + 1, len(samples) - 1)
        elif event.key == 'left':
            idx[0] = max(idx[0] - 1, 0)

    fig = plt.figure(1, figsize=(16, 8))
    fig.canvas.mpl_connect('key_press_event', on_key)

    current = -1
    while plt.fignum_exists(1):
        if idx[0] != current:
            current = idx[0]
            path, cat = samples[current]
            print(f"[{current+1}/{len(samples)}] {cat}: {os.path.basename(path)}")
            show_single_image(model, path, category=cat, fig_num=1)
            fig = plt.figure(1)
            fig.canvas.mpl_connect('key_press_event', on_key)
        plt.pause(0.2)

    print("\nDemo finished.")


def run_interactive(model):
    """Let presenter pick category, then show random image from it."""
    while True:
        print("\nCategories: [1] Real  [2] Deepfakes  [3] Face2Face  [4] FaceSwap  [5] NeuralTextures  [Q] Quit")
        choice = input("Pick a category: ").strip()
        if choice.lower() == 'q':
            break
        cats = {
            '1': 'Real', '2': 'Deepfakes', '3': 'Face2Face',
            '4': 'FaceSwap', '5': 'NeuralTextures',
        }
        cat = cats.get(choice)
        if not cat:
            print("Invalid choice.")
            continue
        cat_dir = os.path.join(TEST_DIR, cat)
        files = [f for f in os.listdir(cat_dir) if f.endswith('.jpg')]
        pick = random.choice(files)
        path = os.path.join(cat_dir, pick)
        print(f"  → {pick}")
        show_single_image(model, path, category=cat)
        plt.show(block=False)


def main():
    parser = argparse.ArgumentParser(description="FGSF-Net Live Demo")
    parser.add_argument('--image', type=str, help='Path to a single image')
    parser.add_argument('--wild', action='store_true',
                        help='Enable face detection + cropping for wild/examiner images')
    parser.add_argument('--interactive', action='store_true', help='Interactive category picker')
    parser.add_argument('--n', type=int, default=2, help='Samples per category in batch mode')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    model = load_model()

    if args.image:
        show_single_image(model, args.image, crop_face=args.wild)
        plt.show()
    elif args.interactive:
        run_interactive(model)
    else:
        samples = get_sample_images(n_per_category=args.n)
        random.shuffle(samples)
        run_batch_demo(model, samples)


if __name__ == '__main__':
    main()
