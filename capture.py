import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import cv2
import os
import glob
import time
import concurrent.futures
import queue

from face_utils import find_face, get_roi_rect, extract_face_70percent

# =========================
# Настройки
# =========================
DEFAULT_SAVE_DIR = os.path.abspath("photos")
INTERVAL = 0.1              # 10 кадров в секунду (было 0.5)
DATASET_SIZE = 224

SAVE_DIR = DEFAULT_SAVE_DIR
os.makedirs(SAVE_DIR, exist_ok=True)

# =========================
# ПУЛ ВОРКЕРОВ (2 потока)
# =========================
executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
result_queue = queue.Queue()

# =========================
# GUI
# =========================
root = tk.Tk()
root.title("Сбор датасета — Многопоточный")
root.geometry("1200x800")

saved_count = 0
capturing = False
last_capture = 0
active_workers = 0

def get_next_index(folder):
    existing = glob.glob(os.path.join(folder, "img_*.jpg"))
    numbers = [int(os.path.splitext(os.path.basename(p))[0].split("_")[1]) 
               for p in existing if os.path.basename(p).startswith("img_")]
    return max(numbers) if numbers else 0

saved_count = get_next_index(SAVE_DIR)

# Панель выбора папки
folder_frame = tk.Frame(root)
folder_frame.pack(pady=10, padx=15, fill="x")
folder_label = tk.Label(folder_frame, text=f"Папка: {SAVE_DIR}", font=("Arial", 11), anchor="w")
folder_label.pack(side="left", fill="x", expand=True)

def choose_folder():
    global SAVE_DIR, saved_count
    chosen = filedialog.askdirectory(title="Выберите папку", initialdir=SAVE_DIR)
    if chosen:
        SAVE_DIR = chosen
        os.makedirs(SAVE_DIR, exist_ok=True)
        saved_count = get_next_index(SAVE_DIR)
        folder_label.config(text=f"Папка: {SAVE_DIR}")
        counter_label.config(text=f"Сохранено: {saved_count}")

tk.Button(folder_frame, text="Выбрать папку...", font=("Arial", 11), command=choose_folder).pack(side="right")

# Счётчик + статус
status_frame = tk.Frame(root)
status_frame.pack(pady=5)
counter_label = tk.Label(status_frame, text=f"Сохранено: {saved_count}", font=("Arial", 16, "bold"))
counter_label.pack(side="left", padx=10)
worker_label = tk.Label(status_frame, text="Воркеры: 0/2", font=("Arial", 12), fg="gray")
worker_label.pack(side="left", padx=10)

# Контейнер рамок
frame_container = tk.Frame(root)
frame_container.pack(pady=10)

camera_frame = tk.LabelFrame(frame_container, text="Камера: красная=лицо, зелёная=итоговый кадр", padx=5, pady=5)
camera_frame.pack(side="left", padx=15)
camera_label = tk.Label(camera_frame)
camera_label.pack()

saved_frame = tk.LabelFrame(frame_container, text="Результат (последний обработанный)", padx=5, pady=5)
saved_frame.pack(side="left", padx=15)
saved_label = tk.Label(saved_frame)
saved_label.pack()

_placeholder = ImageTk.PhotoImage(Image.new("RGB", (DATASET_SIZE, DATASET_SIZE), color=(240, 240, 240)))
saved_label.configure(image=_placeholder)
saved_label.image = _placeholder

# =========================
# Камера
# =========================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Не удалось открыть камеру")

# =========================
# Превью
# =========================
def update_camera_preview(frame_bgr, face_rect, roi_rect):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    
    if face_rect is not None:
        x, y, w, h = face_rect
        cv2.rectangle(rgb, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.putText(rgb, "Лицо", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    
    if roi_rect is not None:
        x, y, w, h = roi_rect
        cv2.rectangle(rgb, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.putText(rgb, "Итоговый кадр", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    img = Image.fromarray(rgb)
    img.thumbnail((500, 500))
    photo = ImageTk.PhotoImage(img)
    camera_label.configure(image=photo)
    camera_label.image = photo

def update_saved_preview(processed_bgr):
    rgb = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB)
    photo = ImageTk.PhotoImage(Image.fromarray(rgb))
    saved_label.configure(image=photo)
    saved_label.image = photo

# =========================
# Управление
# =========================
def start_capture(event):
    global capturing
    capturing = True

def stop_capture(event):
    global capturing
    capturing = False

# =========================
# ВОРКЕР (выполняется в отдельном потоке)
# =========================
def process_worker(frame_copy, filepath, count):
    """Тяжёлая обработка в фоновом потоке."""
    try:
        processed, _, _ = extract_face_70percent(frame_copy, target_size=DATASET_SIZE, face_ratio=0.70)
        cv2.imwrite(filepath, processed)
        return True, processed, count
    except Exception as e:
        return False, str(e), count

def on_task_done(future):
    """Callback при завершении задачи."""
    try:
        success, data, count = future.result()
        result_queue.put((success, data, count))
    except Exception as e:
        result_queue.put((False, str(e), 0))

# =========================
# Основной цикл
# =========================
def update():
    global last_capture, saved_count, active_workers
    
    # --- Обработка завершённых задач (из главного потока) ---
    try:
        while True:
            success, data, count = result_queue.get_nowait()
            active_workers = max(0, active_workers - 1)
            worker_label.config(text=f"Воркеры: {active_workers}/2")
            
            if success:
                saved_count = count
                counter_label.config(text=f"Сохранено: {saved_count}")
                update_saved_preview(data)
            else:
                print(f"Ошибка обработки: {data}")
            result_queue.task_done()
    except queue.Empty:
        pass
    
    # --- Захват кадра ---
    ret, frame = cap.read()
    if not ret:
        root.after(10, update)
        return
    
    # Быстрая детекция для превью
    face_rect = find_face(frame)
    roi_rect = get_roi_rect(face_rect, frame.shape, margin_ratio=0.5)
    update_camera_preview(frame, face_rect, roi_rect)
    
    # --- Съёмка (не блокирует!) ---
    if capturing and time.time() - last_capture >= INTERVAL:
        # Не ждём, если оба воркера заняты — пропускаем кадр
        if active_workers < 2:
            saved_count += 1
            filename = f"img_{saved_count:05d}.jpg"
            filepath = os.path.join(SAVE_DIR, filename)
            
            # Копируем кадр, чтобы избежать race condition
            frame_copy = frame.copy()
            
            active_workers += 1
            worker_label.config(text=f"Воркеры: {active_workers}/2", fg="orange" if active_workers == 2 else "gray")
            
            future = executor.submit(process_worker, frame_copy, filepath, saved_count)
            future.add_done_callback(lambda f: on_task_done(f))
            
            last_capture = time.time()
        # else: оба воркера заняты — пропускаем кадр, не накапливаем очередь
    
    root.after(5, update)  # 5 мс — максимально плавно

# =========================
# Кнопка
# =========================
capture_button = tk.Button(
    root, text="СНИМАТЬ (ЗАЖМИ)", font=("Arial", 16, "bold"), width=20, height=2
)
capture_button.pack(pady=20)
capture_button.bind("<ButtonPress-1>", start_capture)
capture_button.bind("<ButtonRelease-1>", stop_capture)

# =========================
# Закрытие
# =========================
def on_close():
    print("Завершение воркеров...")
    executor.shutdown(wait=False)
    cap.release()
    root.destroy()

root.protocol("WM_DELETE_WINDOW", on_close)
update()
root.mainloop()
