# News Topic Classifier - BERT

A state-of-the-art text classification system using BERT (Bidirectional Encoder Representations from Transformers) to classify news articles into topics.

## Overview

This project implements a fine-tuned BERT model for multi-class text classification on the AG News dataset, categorizing news articles into four topics:
- World News
- Sports
- Business
- Science/Technology

## Skills Demonstrated

- Transformer Models (BERT)
- Natural Language Processing (NLP)
- Transfer Learning
- Fine-tuning Pre-trained Models
- Text Classification
- HuggingFace Transformers
- GPU/CUDA Optimization

## Project Structure

```
news-topic-classifier/
├── src/
│   └── train.py              # BERT training and evaluation script
├── data/                      # Dataset cache (auto-downloaded)
├── models/                    # Saved model checkpoints
├── results/
│   └── ag_news_bert_results/ # Training results and metrics
├── README.md
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Training

```bash
cd src
python train.py
```

The script will:
1. Download and load the AG News dataset
2. Tokenize text using BERT tokenizer
3. Fine-tune BERT model on the dataset
4. Evaluate performance and save results

## Model Details

- **Base Model**: `bert-base-uncased`
- **Task**: Multi-class classification (4 classes)
- **Max Sequence Length**: 128 tokens
- **Training Features**:
  - Automatic mixed precision (AMP)
  - CUDA/GPU acceleration
  - Batch tokenization
  - Gradient accumulation

## Dataset

- **Source**: AG News Corpus
- **Classes**: 4 (World, Sports, Business, Sci/Tech)
- **Size**: 120,000 training samples, 7,600 test samples

## Performance Metrics

The model tracks:
- Accuracy
- F1-Score
- Training/Validation Loss
- Per-class performance

## Requirements

- GPU with CUDA support (recommended)
- Python 3.8+
- Sufficient disk space for model and dataset caching

## Dependencies

- transformers
- datasets
- torch
- scikit-learn
- numpy
# news-topic-classifier
