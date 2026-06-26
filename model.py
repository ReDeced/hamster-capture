import os
import glob
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image

import config
from model_arch import EmotionClassifier13

# ==========================================
# ДАТАСЕТ
# ==========================================
class HamsterEmotionDataset(Dataset):
    def __init__(self, base_dir, transform=None):
        self.base_dir = base_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []
        self.class_names = config.CLASS_NAMES
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        
        for class_name in self.class_names:
            class_dir = os.path.join(base_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.JPG', '*.JPEG', '*.PNG']:
                for img_path in glob.glob(os.path.join(class_dir, ext)):
                    self.image_paths.append(img_path)
                    self.labels.append(self.class_to_idx[class_name])
        
        if len(self.image_paths) == 0:
            raise RuntimeError("Не найдено картинок")
        print(f"Успешно загружено: {len(self.image_paths)} изображений по {config.NUM_CLASSES} классам.")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')
        label = self.labels[idx]
        if self.transform:
            img = self.transform(img)
        return img, label

class TransformedSubset(Dataset):
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform
    def __getitem__(self, idx):
        x, y = self.subset[idx]
        return self.transform(x), y
    def __len__(self):
        return len(self.subset)

train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ==========================================
# ЧЕКПОИНТЫ
# ==========================================
def find_latest_checkpoint():
    best = os.path.join(config.CHECKPOINT_DIR, "best_model.pth")
    if os.path.exists(best):
        return best
    checkpoints = glob.glob(os.path.join(config.CHECKPOINT_DIR, "checkpoint_epoch_*.pth"))
    if not checkpoints:
        return None
    checkpoints.sort(key=lambda p: int(os.path.basename(p).split("_")[-1].replace(".pth", "")))
    return checkpoints[-1]

def load_checkpoint(model, optimizer, scheduler, path, device):
    print(f"Загрузка: {path}")
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    if optimizer and 'optimizer_state_dict' in ckpt:
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    if scheduler and 'scheduler_state_dict' in ckpt:
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
    print(f"  Эпоха {ckpt.get('epoch', '?')}, Val Acc: {ckpt.get('val_acc', 0):.4f}")
    return ckpt.get('epoch', 0), ckpt.get('val_acc', 0.0), ckpt.get('history', [])

def save_checkpoint(model, optimizer, scheduler, epoch, val_acc, val_loss, history, path):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'val_acc': val_acc, 'val_loss': val_loss, 'history': history,
    }, path)

# ==========================================
# ОБУЧЕНИЕ
# ==========================================
def main():
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device}")
    
    dataset = HamsterEmotionDataset(base_dir=config.DATASET_DIR)
    train_n = int(0.8 * len(dataset))
    val_n = len(dataset) - train_n
    train_set, val_set = random_split(dataset, [train_n, val_n])
    
    train_loader = DataLoader(TransformedSubset(train_set, train_transforms),
                              batch_size=config.BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(TransformedSubset(val_set, val_transforms),
                            batch_size=config.BATCH_SIZE, shuffle=False, num_workers=2)
    
    model = EmotionClassifier13().to(device)
    model.set_frozen_layers()
    
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)
    criterion = nn.CrossEntropyLoss()
    
    start_epoch, best_val_acc, history, epochs_no_improve = 0, 0.0, [], 0
    
    if config.RESUME_TRAINING:
        ckpt_path = find_latest_checkpoint()
        if ckpt_path:
            start_epoch, best_val_acc, history = load_checkpoint(model, optimizer, scheduler, ckpt_path, device)
        else:
            print("Чекпоинты не найдены. Начинаем с нуля.")
    
    print(f"\nСтарт с эпохи {start_epoch + 1}, цель: {config.TARGET_ACC:.0%}")
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Параметров: {total:,}, обучаемых: {trainable:,}")
    
    for epoch in range(start_epoch, config.EPOCHS):
        # Train
        model.train()
        run_loss, correct, total_samples = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            run_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total_samples += y.size(0)
        train_loss = run_loss / total_samples
        train_acc = correct / total_samples
        
        # Val
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                loss = criterion(out, y)
                val_loss += loss.item() * x.size(0)
                val_correct += (out.argmax(1) == y).sum().item()
                val_total += y.size(0)
        val_acc = val_correct / val_total
        val_loss = val_loss / val_total
        
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_acc)
        if optimizer.param_groups[0]['lr'] != old_lr:
            print(f"  >>> LR: {old_lr:.2e} -> {optimizer.param_groups[0]['lr']:.2e}")
        
        history.append({
            'epoch': epoch + 1, 'train_loss': train_loss, 'train_acc': train_acc,
            'val_loss': val_loss, 'val_acc': val_acc, 'lr': optimizer.param_groups[0]['lr']
        })
        
        print(f"Эпоха [{epoch+1}/{config.EPOCHS}] | "
              f"Train: {train_loss:.4f}/{train_acc:.4f} | "
              f"Val: {val_loss:.4f}/{val_acc:.4f} | "
              f"LR: {optimizer.param_groups[0]['lr']:.2e}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(model, optimizer, scheduler, epoch+1, val_acc, val_loss, history,
                          os.path.join(config.CHECKPOINT_DIR, "best_model.pth"))
            print(f"  >>> Лучшая модель сохранена! ({val_acc:.4f})")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        
        if (epoch + 1) % 5 == 0:
            save_checkpoint(model, optimizer, scheduler, epoch+1, val_acc, val_loss, history,
                          os.path.join(config.CHECKPOINT_DIR, f"checkpoint_epoch_{epoch+1}.pth"))
            print(f"  >>> Checkpoint эпохи {epoch+1}")
        
        if best_val_acc >= config.TARGET_ACC:
            print(f"\n*** Цель {config.TARGET_ACC:.0%} достигнута! ***")
            break
        if epochs_no_improve >= config.PATIENCE:
            print(f"\n!!! Early stopping ({config.PATIENCE} эпох без улучшений)")
            break
    
    torch.save(model.state_dict(), os.path.join(config.BASE_DIR, "emotion_model_13.pth"))
    with open(os.path.join(config.CHECKPOINT_DIR, "training_history.json"), 'w') as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    
    print(f"\nГотово! Лучшая Val Acc: {best_val_acc:.4f}")

if __name__ == "__main__":
    main()
