# System Architecture

## Overview

This document describes the architecture of the Cancer Detection system using Genetic Algorithm-Optimized Deep Learning Ensemble.

## Architecture Flow

```
Data Preprocessing
        │
        ▼
Create Base Models
        │
        ▼
    Meta-Model
        │
        ▼
Genetic Algorithm
 (Initialization)
        │
        ▼
Train Base Models
(k-Fold Training)
        │
        ▼
Genetic Algorithm
   (Fitness, 
Selection, Crossover, 
    Mutation)
        │
        ▼
Optimal Model Selection
        │
        ▼
Final Prediction
        │
        ▼
   Reporting
```

## Component Details

### 1. Data Preprocessing
- **Input**: Raw medical images (PNG, JPG, BMP)
- **Processing**: 
  - Image resizing to 128x128x3
  - Normalization (pixel values / 255.0)
  - Data augmentation (rotation, shift, shear, zoom, flip)
- **Output**: Preprocessed image arrays with labels

### 2. Base Models
- **MobileNet**: Lightweight CNN for mobile deployment
- **EfficientNet**: Efficient CNN with compound scaling
- **InceptionV3**: Multi-scale feature extraction
- **Transfer Learning**: Pre-trained on ImageNet weights
- **Fine-tuning**: Frozen base layers, trainable top layers

### 3. Meta-Model
- **Architecture**: Dense neural network
- **Input**: Concatenated predictions from base models
- **Layers**: 
  - Dense(128, ReLU)
  - Dropout(0.5)
  - Dense(num_classes, Softmax)
- **Purpose**: Learn optimal combination of base model predictions

### 4. Genetic Algorithm
- **Population Size**: 10 individuals
- **Generations**: 20 iterations
- **Mutation Rate**: 0.1
- **Selection**: Top 50% based on fitness
- **Crossover**: Single-point crossover
- **Mutation**: Random weight and index changes

### 5. K-Fold Cross Validation
- **Splits**: 5-fold stratified cross-validation
- **Purpose**: Robust model evaluation
- **Implementation**: StratifiedKFold from scikit-learn

## Data Flow

1. **Input**: Medical images organized in class-specific directories
2. **Preprocessing**: Image loading, resizing, and augmentation
3. **Training**: Base models trained on k-fold splits
4. **Optimization**: Genetic algorithm optimizes ensemble weights
5. **Evaluation**: Performance metrics calculated on test sets
6. **Output**: Classification results and performance reports

## Performance Metrics

- **Accuracy**: Overall classification accuracy
- **Precision**: Per-class precision scores
- **Recall**: Per-class recall scores
- **F1-Score**: Harmonic mean of precision and recall
- **Classification Report**: Detailed per-class performance

## Scalability Considerations

- **Memory**: Efficient batch processing for large datasets
- **Computation**: GPU acceleration for deep learning models
- **Storage**: Model checkpointing and result caching
- **Parallelization**: Multi-GPU support for training

## Dependencies

- **Deep Learning**: TensorFlow 2.x, Keras
- **Data Processing**: NumPy, Pandas, scikit-learn
- **Image Processing**: PIL, OpenCV
- **Visualization**: Matplotlib, Seaborn
- **Development**: Jupyter Notebooks
