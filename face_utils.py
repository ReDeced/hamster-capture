import os
import cv2
import numpy as np
from PIL import Image
import urllib.request

# ==========================================
# ПУТИ К МОДЕЛЯМ DNN
# ==========================================
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
os.makedirs(MODELS_DIR, exist_ok=True)

PROTOTXT_PATH = os.path.join(MODELS_DIR, "deploy.prototxt")
CAFFEMODEL_PATH = os.path.join(MODELS_DIR, "res10_300x300_ssd_iter_140000.caffemodel")

# ==========================================
# АВТО-СКАЧИВАНИЕ
# ==========================================
def _download_model():
    if os.path.exists(PROTOTXT_PATH) and os.path.exists(CAFFEMODEL_PATH):
        return True
    print("Скачивание модели детекции лиц...")
    urls = {
        PROTOTXT_PATH: "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
        CAFFEMODEL_PATH: "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"
    }
    for path, url in urls.items():
        if not os.path.exists(path):
            try:
                print(f"  -> {os.path.basename(path)}")
                urllib.request.urlretrieve(url, path)
            except Exception as e:
                print(f"  Ошибка: {e}")
                return False
    print("Модель загружена.")
    return True

# ==========================================
# DNN NET (ленивая инициализация)
# ==========================================
_DNN_NET = None

def _get_dnn_net():
    global _DNN_NET
    if _DNN_NET is None:
        if _download_model():
            _DNN_NET = cv2.dnn.readNetFromCaffe(PROTOTXT_PATH, CAFFEMODEL_PATH)
            if cv2.cuda.getCudaEnabledDeviceCount() > 0:
                _DNN_NET.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                _DNN_NET.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
    return _DNN_NET

# ==========================================
# rembg — СЕССИЯ (ключевое ускорение!)
# ==========================================
try:
    from rembg import remove as _rembg_remove
    from rembg.session_factory import new_session
    REMBG_AVAILABLE = True
except ImportError:
    REMBG_AVAILABLE = False

class BackgroundRemover:
    """Синглтон сессии rembg. Создаётся один раз, переиспользуется всегда."""
    _session = None
    _initialized = False

    @classmethod
    def get_session(cls):
        if not cls._initialized and REMBG_AVAILABLE:
            print("Инициализация rembg session (один раз)...")
            cls._session = new_session("u2net")
            cls._initialized = True
        return cls._session

    @classmethod
    def remove(cls, img_bgr):
        if not REMBG_AVAILABLE:
            b, g, r = cv2.split(img_bgr)
            a = np.full(b.shape, 255, dtype=np.uint8)
            return cv2.merge([b, g, r, a])
        
        pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        rgba_pil = _rembg_remove(pil, session=cls.get_session())
        return cv2.cvtColor(np.array(rgba_pil), cv2.COLOR_RGBA2BGRA)

# ==========================================
# Haar (fallback)
# ==========================================
FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# ==========================================
# УТИЛИТЫ
# ==========================================
def _is_valid_face_box(x, y, w, h, img_w, img_h):
    if w <= 0 or h <= 0:
        return False
    aspect = w / h
    if aspect < 0.5 or aspect > 1.8:
        return False
    if w * h < img_w * img_h * 0.02:
        return False
    return True

def find_face(img_bgr):
    """DNN primary -> Haar fallback."""
    h, w = img_bgr.shape[:2]
    net = _get_dnn_net()
    
    if net is not None:
        blob = cv2.dnn.blobFromImage(img_bgr, 1.0, (300, 300), [104.0, 177.0, 123.0], False, False)
        net.setInput(blob)
        detections = net.forward()
        
        best = None
        best_score = -1.0
        
        for i in range(detections.shape[2]):
            conf = float(detections[0, 0, i, 2])
            if conf < 0.7:
                continue
            
            x1 = int(detections[0, 0, i, 3] * w)
            y1 = int(detections[0, 0, i, 4] * h)
            x2 = int(detections[0, 0, i, 5] * w)
            y2 = int(detections[0, 0, i, 6] * h)
            
            fw, fh = x2 - x1, y2 - y1
            if not _is_valid_face_box(x1, y1, fw, fh, w, h):
                continue
            
            area_ratio = (fw * fh) / (w * h)
            cx, cy = x1 + fw/2, y1 + fh/2
            dist = ((cx - w/2)**2 + (cy - h/2)**2) ** 0.5
            norm_dist = dist / max(w, h)
            score = conf + area_ratio * 2.0 - norm_dist * 0.3
            
            if score > best_score:
                best = (x1, y1, fw, fh)
                best_score = score
        
        if best is not None:
            return best
    
    # Haar fallback
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(gray, 1.1, 4, minSize=(60, 60))
    valid = [(x, y, fw, fh) for (x, y, fw, fh) in faces 
             if _is_valid_face_box(x, y, fw, fh, w, h)]
    return sorted(valid, key=lambda f: f[2]*f[3], reverse=True)[0] if valid else None

def get_roi_rect(face_rect, img_shape, margin_ratio=0.5):
    if face_rect is None:
        h, w = img_shape[:2]
        return (0, 0, w, int(h * 0.6))
    
    x, y, fw, fh = face_rect
    margin = int(margin_ratio * max(fw, fh))
    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(img_shape[1], x + fw + margin)
    y2 = min(img_shape[0], y + fh + margin)
    return (x1, y1, x2 - x1, y2 - y1)

def extract_face_70percent(img_bgr, target_size=224, face_ratio=0.70, max_rembg_size=400):
    """
    Оптимизированная версия:
    - ROI уменьшается перед rembg, если слишком большой
    - rembg использует переиспользуемую сессию
    """
    h, w = img_bgr.shape[:2]
    
    face = find_face(img_bgr)
    roi_rect = get_roi_rect(face, img_bgr.shape, margin_ratio=0.5)
    x1, y1, rw, rh = roi_rect
    x2, y2 = x1 + rw, y1 + rh
    roi = img_bgr[y1:y2, x1:x2]
    
    # ОПТИМИЗАЦИЯ: даунскейл перед rembg
    roi_h, roi_w = roi.shape[:2]
    if max(roi_h, roi_w) > max_rembg_size:
        scale = max_rembg_size / max(roi_h, roi_w)
        small_w = max(1, int(roi_w * scale))
        small_h = max(1, int(roi_h * scale))
        roi_small = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_AREA)
    else:
        roi_small = roi
    
    # Удаляем фон на уменьшенном ROI (быстро!)
    roi_rgba = BackgroundRemover.remove(roi_small)
    
    # Восстанавливаем размер, если уменьшали
    if roi_small is not roi:
        roi_rgba = cv2.resize(roi_rgba, (roi_w, roi_h), interpolation=cv2.INTER_LANCZOS4)
    
    # Композитинг на белый фон
    alpha = roi_rgba[:, :, 3:4].astype(np.float32) / 255.0
    rgb = roi_rgba[:, :, :3].astype(np.float32)
    white = np.full_like(rgb, 255.0)
    content = (rgb * alpha + white * (1.0 - alpha)).astype(np.uint8)
    
    # Масштабируем весь ROI
    ch, cw = content.shape[:2]
    scale = (target_size * 0.95) / max(ch, cw)
    new_h = max(1, int(ch * scale))
    new_w = max(1, int(cw * scale))
    
    resized = cv2.resize(content, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    
    canvas = np.full((target_size, target_size, 3), 255, dtype=np.uint8)
    y_off = (target_size - new_h) // 2
    x_off = (target_size - new_w) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
    
    return canvas, (x1, y1), roi_rect

def draw_face_box(img_bgr, face_rect, color=(0, 255, 0), thickness=2):
    if face_rect is not None:
        x, y, w, h = face_rect
        cv2.rectangle(img_bgr, (x, y), (x + w, y + h), color, thickness)
    return img_bgr
