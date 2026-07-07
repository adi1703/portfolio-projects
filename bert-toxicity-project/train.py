import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from model import ToxicModel
from dataset import ToxicDataset

# =========================
# 1. LOAD DATASET
# =========================
print("Loading CSV...")

df = pd.read_csv("/content/portfolio-projects/bert-toxicity-project/jigsaw_data/train.csv")

# Use only 10k rows for faster training/testing
df = df.sample(n=10000, random_state=42)

print("Rows loaded:", len(df))

# =========================
# 2. PREPARE INPUTS + LABELS
# =========================
print("Preparing labels...")

texts = df["comment_text"].fillna("").values

labels = df[
    [
        "toxic",
        "severe_toxic",
        "obscene",
        "threat",
        "insult",
        "identity_hate"
    ]
].values.astype("float32")

# =========================
# 3. TRAIN / VAL SPLIT
# =========================
print("Splitting dataset...")

X_train, X_val, y_train, y_val = train_test_split(
    texts,
    labels,
    test_size=0.1,
    random_state=42
)

# =========================
# 4. DATASETS + DATALOADERS
# =========================
print("Creating datasets...")

train_dataset = ToxicDataset(X_train, y_train)
val_dataset = ToxicDataset(X_val, y_val)

print("Creating dataloaders...")

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=2
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    num_workers=2
)

# =========================
# 5. MODEL SETUP
# =========================
print("Loading model...")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = ToxicModel().to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=2e-5
)

loss_fn = torch.nn.BCEWithLogitsLoss()

# =========================
# 6. TRAINING LOOP
# =========================
epochs = 2

print("Starting training...")

for epoch in range(epochs):

    print(f"\nEpoch {epoch+1}/{epochs} started")

    model.train()
    total_loss = 0

    for batch_idx, batch in enumerate(train_loader):

        if batch_idx % 50 == 0:
            print(f"Batch {batch_idx}")

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels_batch = batch["labels"].to(device)

        optimizer.zero_grad()

        outputs = model(
            input_ids,
            attention_mask
        )

        loss = loss_fn(
            outputs,
            labels_batch
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)

    print(
        f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f}"
    )

# =========================
# 7. SAVE MODEL
# =========================
torch.save(
    model.state_dict(),
    "toxicity_model.pt"
)

print("\n✅ Model saved successfully!")