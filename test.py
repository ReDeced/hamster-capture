import os
import glob
import random
import torch
from torchvision import transforms
from PIL import Image, ImageDraw, ImageFont
import cv2
import config
from model_arch import EmotionClassifier13
from face_utils import extract_face_70percent

# ==========================================
# Трансформация
# ==========================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ==========================================
# УТИЛИТЫ
# ==========================================
def find_weights():
    for name in ["best_model.pth", "emotion_model_13.pth"]:
        path = os.path.join(config.CHECKPOINT_DIR, name) if name.startswith("best") else os.path.join(config.BASE_DIR, name)
        if os.path.exists(path):
            return path
    raise FileNotFoundError("Веса не найдены")

def load_model(path, device):
    model = EmotionClassifier13().to(device)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        model.load_state_dict(ckpt['model_state_dict'])
        info = f"эпоха {ckpt.get('epoch', '?')}, val_acc {ckpt.get('val_acc', 0):.4f}"
    else:
        model.load_state_dict(ckpt)
        info = "plain weights"
    model.eval()
    return model, info

def pick_random():
    """Ищет фото в папке EMOTIONS/Emotion[1-10]/"""
    images = []
    dataset_dir = getattr(config, 'DATASET_DIR', os.path.join(config.BASE_DIR, "EMOTIONS"))
    
    for cls in config.CLASS_NAMES:
        folder = os.path.join(dataset_dir, cls)
        if os.path.isdir(folder):
            for ext in ('*.jpg', '*.jpeg', '*.png', '*.bmp', '*.JPG', '*.JPEG', '*.PNG'):
                images.extend(glob.glob(os.path.join(folder, ext)))
    
    if not images:
        raise RuntimeError(
            f"Нет фото в {dataset_dir}\n"
            f"Ожидались папки: {', '.join(config.CLASS_NAMES)}"
        )
    
    path = random.choice(images)
    # Истинный класс — имя родительской папки
    true_class = os.path.basename(os.path.dirname(path))
    return path, true_class

def predict(model, image_path, device):
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise ValueError(f"Не удалось загрузить {image_path}")
    
    processed_bgr, _, _ = extract_face_70percent(img_bgr, target_size=224, face_ratio=0.70)
    
    rgb_array = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb_array)
    tensor = transform(pil_img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        out = model(tensor)
        probs = torch.softmax(out, 1)
        conf, pred = torch.max(probs, 1)
    
    return pred.item(), conf.item(), probs[0].cpu().numpy()

def show(image_path, true, pred_idx, conf, all_probs):
    pred = config.CLASS_NAMES[pred_idx]
    img = Image.open(image_path).convert('RGB').resize((400, 400))
    draw = ImageDraw.Draw(img)
    ok = (true == pred)
    draw.rectangle([0, 0, 399, 399], outline=(0, 255, 0) if ok else (255, 0, 0), width=5)
    
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
        font_s = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    except Exception:
        font = font_s = ImageFont.load_default()
    
    lines = [f"Истина:  {true}", f"Предск.: {pred} ({pred_idx})", f"Уверен.: {conf:.2%}"]
    if not ok:
        lines.append(f"Вероятность истинного: {all_probs[config.CLASS_NAMES.index(true)]:.2%}")
    
    h = len(lines) * 24 + 10
    draw.rectangle([10, 10, 390, 10 + h], fill=(0, 0, 0, 180))
    for i, line in enumerate(lines):
        draw.text((15, 15 + i*24), line, fill=(255, 255, 255), font=font if i < 2 else font_s)
    
    img.show()

# ==========================================
# MAIN
# ==========================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = find_weights()
    print(f"Веса: {os.path.basename(path)}")
    model, info = load_model(path, device)
    print(f"Модель: {info}")
    
    img_path, true = pick_random()
    print(f"\nФайл: {os.path.basename(img_path)} | Истина: {true}")
    
    pred_idx, conf, probs = predict(model, img_path, device)
    pred = config.CLASS_NAMES[pred_idx]
    print(f"Предсказан: {pred} ({pred_idx}) | Уверен: {conf:.2%}")
    print("✅ Угадано!" if pred == true else f"❌ Ошибка")
    
    show(img_path, true, pred_idx, conf, probs)

if __name__ == "__main__":
    main()
