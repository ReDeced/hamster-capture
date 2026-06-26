import os
import time
import torch
import cv2
import numpy as np
from torchvision import transforms
from PIL import Image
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
# ПУТЬ К ПРИМЕРАМ ЭМОЦИЙ
# ==========================================
EXAMPLES_DIR = os.path.join(config.BASE_DIR, "example_emotions")

def get_example_photo(emotion_idx):
    """Ищет фото примера для эмоции (0..9 -> Emotion1..Emotion10)."""
    if not os.path.isdir(EXAMPLES_DIR):
        return None
    
    target_num = emotion_idx + 1
    
    import glob
    pattern = os.path.join(EXAMPLES_DIR, f"photo_{target_num}_*.jpg")
    matches = glob.glob(pattern)
    if matches:
        return matches[0]
    
    # Fallback
    all_photos = glob.glob(os.path.join(EXAMPLES_DIR, "*.jpg"))
    for photo in all_photos:
        basename = os.path.basename(photo)
        if f"_{target_num}_" in basename or basename.startswith(f"photo_{target_num}"):
            return photo
    
    return None

def load_example_image(emotion_idx, target_size=460):
    """Загружает пример эмоции как есть — без вырезки лица, только ресайз."""
    path = get_example_photo(emotion_idx)
    if path is None:
        return None
    
    img = cv2.imread(path)
    if img is None:
        return None
    
    # Просто ресайзим под размер панели, сохраняя пропорции
    h, w = img.shape[:2]
    scale = target_size / max(h, w)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    
    # Центрируем на чёрном фоне target_size x target_size
    canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    y_off = (target_size - new_h) // 2
    x_off = (target_size - new_w) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
    
    return canvas

# ==========================================
# ЗАГРУЗКА МОДЕЛИ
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
        print(f"  Эпоха {ckpt.get('epoch', '?')}, Val Acc: {ckpt.get('val_acc', 0):.4f}")
    else:
        model.load_state_dict(ckpt)
    model.eval()
    return model

# ==========================================
# ОТРИСОВКА ПАНЕЛЕЙ
# ==========================================
PREVIEW_SIZE = config.CAMERA_PREVIEW_SIZE  # 500

def draw_main_panel(canvas, processed_bgr, class_idx, class_name, confidence, all_probs, top3_idx):
    """Рисует левую панель с камерой и предсказанием."""
    disp = cv2.resize(processed_bgr, (PREVIEW_SIZE, PREVIEW_SIZE))
    
    # Инфо-блок
    cv2.rectangle(disp, (10, 10), (480, 140), (0, 0, 0), -1)
    cv2.putText(disp, f"{class_idx} ({class_name})", (20, 50),
               cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    cv2.putText(disp, f"{confidence:.2%}", (20, 85),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    alt = " | ".join([f"{config.CLASS_NAMES[i]}: {all_probs[i]:.1%}" for i in top3_idx])
    cv2.putText(disp, alt, (20, 120),
               cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    
    # Рамка по уверенности
    color = (0, int(255 * confidence), int(255 * (1 - confidence)))
    cv2.rectangle(disp, (0, 0), (PREVIEW_SIZE - 1, PREVIEW_SIZE - 1), color, 4)
    
    # Подсказки
    cv2.putText(disp, "E - пример  |  0-9 - эмоция  |  S - сохранить  |  Q - выход",
               (10, PREVIEW_SIZE - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
    
    canvas[0:PREVIEW_SIZE, 0:PREVIEW_SIZE] = disp

def draw_example_panel(canvas, example_img, class_idx, class_name, is_active):
    """Рисует правую панель с примером эмоции (без обработки лица)."""
    panel_x = PREVIEW_SIZE
    panel_w = PREVIEW_SIZE
    
    # Фон панели
    bg_color = (40, 40, 40) if is_active else (20, 20, 20)
    canvas[0:PREVIEW_SIZE, panel_x:panel_x + panel_w] = bg_color
    
    if example_img is not None:
        # Вставляем готовое изображение (уже отцентрированное)
        img_h, img_w = example_img.shape[:2]
        y_off = (PREVIEW_SIZE - img_h) // 2
        x_off = panel_x + (panel_w - img_w) // 2
        
        # Обрезаем, если выходит за границы
        y1 = max(0, y_off)
        y2 = min(PREVIEW_SIZE, y_off + img_h)
        x1 = max(panel_x, x_off)
        x2 = min(panel_x + panel_w, x_off + img_w)
        
        src_y1 = 0 if y_off >= 0 else -y_off
        src_x1 = 0 if x_off >= panel_x else panel_x - x_off
        
        h = y2 - y1
        w = x2 - x1
        
        if h > 0 and w > 0:
            canvas[y1:y2, x1:x2] = example_img[src_y1:src_y1 + h, src_x1:src_x1 + w]
        
        # Подпись
        label = f"Пример: {class_name}"
        cv2.putText(canvas, label, (panel_x + 20, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    else:
        # Нет примера
        cv2.putText(canvas, "Нет примера", (panel_x + 80, PREVIEW_SIZE // 2),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 100), 2)
        cv2.putText(canvas, f"({class_name})", (panel_x + 100, PREVIEW_SIZE // 2 + 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)
    
    # Рамка панели
    border_color = (0, 255, 0) if is_active else (80, 80, 80)
    cv2.rectangle(canvas, (panel_x, 0), (panel_x + panel_w - 1, PREVIEW_SIZE - 1), border_color, 3)
    
    # Заголовок
    cv2.putText(canvas, "EXAMPLE", (panel_x + 10, PREVIEW_SIZE - 15),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

# ==========================================
# MAIN
# ==========================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device}")
    
    if os.path.isdir(EXAMPLES_DIR):
        print(f"Примеры: {EXAMPLES_DIR}")
    else:
        print(f"WARNING: {EXAMPLES_DIR} не найдена")
    
    path = find_weights()
    print(f"Веса: {os.path.basename(path)}")
    model = load_model(path, device)
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Камера не открылась")
    
    # Состояние
    show_example = False
    example_idx = 0
    example_img = None
    cached_example_idx = -1
    
    print("\nУправление:")
    print("  Q/ESC - выход")
    print("  S     - сохранить кадр")
    print("  E     - показать/скрыть пример текущей эмоции")
    print("  0-9   - показать пример конкретной эмоции\n")
    
    window_w = PREVIEW_SIZE * 2
    window_h = PREVIEW_SIZE
    cv2.namedWindow("Emotion Recognition", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Emotion Recognition", window_w, window_h)
    
    with torch.no_grad():
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # --- Обработка кадра (только для камеры) ---
            processed_bgr, _, _ = extract_face_70percent(frame, target_size=224, face_ratio=0.70)
            rgb_array = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_array)
            tensor = transform(pil_img).unsqueeze(0).to(device)
            
            # --- Предсказание ---
            out = model(tensor)
            probabilities = torch.softmax(out, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
            current_idx = predicted.item()
            current_name = config.CLASS_NAMES[current_idx]
            conf = confidence.item()
            all_probs = probabilities[0].cpu().numpy()
            top3_idx = np.argsort(all_probs)[-3:][::-1]
            
            # --- Обновление примера ---
            if show_example:
                target_idx = example_idx if example_idx >= 0 else current_idx
                
                if target_idx != cached_example_idx:
                    # Загружаем пример как есть — без вырезки лица!
                    example_img = load_example_image(target_idx, target_size=460)
                    cached_example_idx = target_idx
                
                display_idx = target_idx
                display_name = config.CLASS_NAMES[target_idx]
            else:
                display_idx = current_idx
                display_name = current_name
            
            # --- Отрисовка ---
            canvas = np.zeros((window_h, window_w, 3), dtype=np.uint8)
            
            draw_main_panel(canvas, processed_bgr, current_idx, current_name, conf, all_probs, top3_idx)
            draw_example_panel(canvas, example_img, display_idx, display_name, show_example)
            
            cv2.imshow("Emotion Recognition", canvas)
            
            # --- Клавиши ---
            k = cv2.waitKey(1) & 0xFF
            
            if k in (ord('q'), ord('Q'), 27):
                break
            
            elif k in (ord('s'), ord('S')):
                fname = os.path.join(config.BASE_DIR, f"cap_{current_name}_{int(time.time())}.jpg")
                cv2.imwrite(fname, processed_bgr)
                print(f"Сохранено: {fname}")
            
            elif k in (ord('e'), ord('E')):
                show_example = not show_example
                if show_example:
                    example_idx = -1
                    print(f"Пример: ON (текущая: {current_name})")
                else:
                    print("Пример: OFF")
            
            elif ord('0') <= k <= ord('9'):
                idx = k - ord('0')
                if idx < config.NUM_CLASSES:
                    show_example = True
                    example_idx = idx
                    print(f"Пример: {config.CLASS_NAMES[idx]}")
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
