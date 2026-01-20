# BERT.py
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import torch
print("CUDA available:", torch.cuda.is_available())
print("Device count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("Current device:", torch.cuda.get_device_name(0))
# ======================
# 1. Load Dataset
# ======================
print("Loading AG News dataset...")
# Use the updated dataset path
dataset = load_dataset("fancyzhx/ag_news", trust_remote_code=True)
print(dataset)

# Example inspection
print("Example:", dataset["train"][0])

# *** OPTIMIZATION: Use subset for faster training ***
# Full dataset: 120k train samples = hours of training
# Subset: 5k samples = 2-5 minutes
print("Using subset of 5000 training samples for faster training...")
dataset["train"] = dataset["train"].select(range(5000))
dataset["test"] = dataset["test"].select(range(1000))
print(f"Train size: {len(dataset['train'])}, Test size: {len(dataset['test'])}")
# ======================
# 2. Tokenization (FIXED)
# ======================
model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=128,
        # No return_tensors!
    )

print("Tokenizing dataset...")
tokenized_datasets = dataset.map(tokenize_function, batched=True, batch_size=1000)
tokenized_datasets = tokenized_datasets.rename_column("label", "labels")

# DO NOT call set_format() — Trainer will convert to tensors internally
# ======================
# 3. Model Setup
# ======================
num_labels = 4  # World, Sports, Business, Sci/Tech
model = AutoModelForSequenceClassification.from_pretrained(
    model_name, num_labels=num_labels
)

# ======================
# 4. Evaluation Metrics
# ======================
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    acc = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average="weighted")
    return {"accuracy": acc, "f1": f1}

# ======================
# 5. Training Configuration
# ======================
training_args = TrainingArguments(
    output_dir="../results/ag_news_bert_results",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=32,  # Increased from 16 for faster training
    per_device_eval_batch_size=32,
    num_train_epochs=3,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    logging_dir="../results/logs",
    logging_steps=50,  # More frequent logging
    report_to="none",  # Disable W&B etc.
    fp16=torch.cuda.is_available(),  # Use mixed precision if GPU available
)

# ======================
# 6. Initialize Trainer
# ======================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
    compute_metrics=compute_metrics,
)

# ======================
# 7. Train & Evaluate
# ======================
print("Starting training...")
trainer.train()

print("Final evaluation:")
results = trainer.evaluate()
print(results)

# ======================
# 8. Save Final Model
# ======================
model.save_pretrained("../models/ag_news_bert")
tokenizer.save_pretrained("../models/ag_news_bert")
print("Model and tokenizer saved to '../models/ag_news_bert'")