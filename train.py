import torch

from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms
from transformers import AutoImageProcessor, AutoModelForImageClassification
from tqdm import tqdm

# =====================================
# 1. SETTINGS
# =====================================

DATASET_PATH = "dataset_preprocessed"
MODEL_NAME = "google/efficientnet-b0"

BATCH_SIZE = 8
EPOCHS = 5
LEARNING_RATE = 0.0001

torch.manual_seed(42)

# =====================================
# 2. SELECT DEVICE
# =====================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("\nUsing device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# =====================================
# 3. LOAD IMAGE PROCESSOR
# =====================================

processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

# =====================================
# 4. IMAGE TRANSFORMATIONS
# =====================================

normalize = transforms.Normalize(
    mean=processor.image_mean,
    std=processor.image_std,
)

train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(
        brightness=0.1,
        contrast=0.1,
        saturation=0.1,
        hue=0.02,
    ),
    transforms.ToTensor(),
    normalize,
])

val_transform = transforms.Compose([
    transforms.ToTensor(),
    normalize,
])

# =====================================
# 5. LOAD DATASET
# =====================================

train_full = datasets.ImageFolder(DATASET_PATH, transform=train_transform)
val_full = datasets.ImageFolder(DATASET_PATH, transform=val_transform)

print("\nClasses:")
print(train_full.classes)

dataset_size = len(train_full)
train_size = int(0.8 * dataset_size)
val_size = dataset_size - train_size

torch.manual_seed(42)
train_idx, val_idx = random_split(range(dataset_size), [train_size, val_size])

train_dataset = Subset(train_full, train_idx.indices)
val_dataset = Subset(val_full, val_idx.indices)

print("\nNumber of images:")
print(dataset_size)

print("\nTraining images:", len(train_dataset))
print("Validation images:", len(val_dataset))

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# =====================================
# 6. CREATE LABEL MAPS
# =====================================

num_labels = len(train_full.classes)
id2label = {i: label for i, label in enumerate(train_full.classes)}
label2id = {label: i for i, label in enumerate(train_full.classes)}

# =====================================
# 7. LOAD PRETRAINED EFFICIENTNET-B0
# =====================================

print("\nLoading EfficientNet-B0 model...")

model = AutoModelForImageClassification.from_pretrained(
    MODEL_NAME,
    num_labels=num_labels,
    id2label=id2label,
    label2id=label2id,
    ignore_mismatched_sizes=True,
)

model.to(device)

# =====================================
# 8. OPTIMIZER
# =====================================

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

# =====================================
# 9. TRAINING AND VALIDATION
# =====================================

best_accuracy = 0.0
best_state = None

for epoch in range(EPOCHS):

    model.train()
    running_loss = 0.0

    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}")

    for images, labels in progress_bar:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(pixel_values=images, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        progress_bar.set_postfix(loss=f"{loss.item():.4f}")

    average_loss = running_loss / len(train_loader)

    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(pixel_values=images)
            predictions = torch.argmax(outputs.logits, dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = 100 * correct / total

    print(f"\nEpoch {epoch + 1} completed")
    print(f"Average Training Loss: {average_loss:.4f}")
    print(f"Validation Accuracy: {accuracy:.2f}%")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

# =====================================
# 10. SAVE BEST MODEL
# =====================================

if best_state is not None:
    model.load_state_dict(best_state)

SAVE_FOLDER = "banana_disease_model"

print("\nSaving trained model...")

model.save_pretrained(SAVE_FOLDER)
processor.save_pretrained(SAVE_FOLDER)

print("\n=====================================")
print("MODEL TRAINING COMPLETED SUCCESSFULLY!")
print(f"Best Validation Accuracy: {best_accuracy:.2f}%")
print(f"Model saved in: {SAVE_FOLDER}")
print("=====================================")
