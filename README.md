# Cancer Detection using Genetic Algorithm-Optimized Deep Learning Ensemble

## Overview

This project implements a novel approach to cancer detection using a genetic algorithm-optimized ensemble of deep learning models. The system combines multiple pre-trained CNN architectures (MobileNet, EfficientNet, and InceptionV3) with a genetic algorithm to automatically optimize model weights and combinations for improved classification performance.

## Methodology

### Architecture Overview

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

### Key Features

- **Multi-Model Ensemble**: Combines MobileNet, EfficientNet, and InceptionV3 architectures
- **Genetic Algorithm Optimization**: Automatically optimizes model weights and combinations
- **K-Fold Cross Validation**: Ensures robust model evaluation
- **Data Augmentation**: Improves model generalization with image transformations
- **Transfer Learning**: Leverages pre-trained ImageNet weights for better performance

## Installation

### Prerequisites

- Python 3.10+
- TensorFlow 2.x
- Required packages (see requirements.txt)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/cancer-detection.git
cd cancer-detection
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Prepare your dataset:
   - Organize images in class-specific folders
   - Update the dataset path in the notebooks

## Usage

### Quick Start

1. **Data Preparation**: Place your cancer detection dataset in the `data/` directory with class-specific subdirectories.

2. **Run the Main Notebook**: Execute `mainGenetic.ipynb` for the complete pipeline.

3. **Alternative Dataset**: Use `dataset2Genetic.ipynb` for different dataset configurations.

### Configuration

Key parameters you can adjust:

- `IMG_DIM`: Image dimensions (default: 128x128x3)
- `population_size`: Genetic algorithm population size (default: 10)
- `generations`: Number of genetic algorithm generations (default: 20)
- `mutation_rate`: Mutation probability (default: 0.1)
- `n_splits`: K-fold cross-validation splits (default: 5)

## Project Structure

```
cancer-detection/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── notebooks/
│   ├── mainGenetic.ipynb
│   └── dataset2Genetic.ipynb
├── src/
│   ├── models/
│   ├── utils/
│   └── genetic_algorithm.py
├── data/
│   └── (your dataset here)
├── models/
│   └── (saved models)
├── results/
│   └── (output files)
└── docs/
    ├── architecture.md
    └── methodology.md
```

## Results

The genetic algorithm-optimized ensemble approach demonstrates improved performance compared to individual models through:

- Automatic weight optimization
- Intelligent model combination selection
- Robust cross-validation evaluation
- Enhanced generalization capabilities

## Publication

This work has been accepted for publication. The methodology combines:

1. **Deep Learning**: State-of-the-art CNN architectures
2. **Ensemble Methods**: Multiple model combination strategies
3. **Evolutionary Computing**: Genetic algorithm optimization
4. **Medical Imaging**: Cancer detection applications

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this work in your research, please cite:

```bibtex
@article{your_citation_here,
  title={Cancer Detection using Genetic Algorithm-Optimized Deep Learning Ensemble},
  author={Your Name},
  journal={Your Journal},
  year={2024}
}
```

## Contact

For questions or collaborations, please contact: [your.email@domain.com]

## Acknowledgments

- TensorFlow/Keras team for the deep learning framework
- Contributors to the pre-trained models used
- Medical imaging community for dataset resources
