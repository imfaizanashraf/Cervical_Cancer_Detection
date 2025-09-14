"""
Cancer Detection using Genetic Algorithm-Optimized Deep Learning Ensemble

This package contains the source code for the cancer detection system that
combines multiple deep learning models with genetic algorithm optimization.
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__email__ = "your.email@domain.com"

from .genetic_algorithm import GeneticAlgorithmEnsemble
from .utils.data_utils import (
    create_frame,
    k_fold_split,
    get_data_augmentation,
    prepare_data_for_training,
    get_class_names,
    validate_dataset_structure,
    print_dataset_info
)
from .utils.model_utils import (
    create_base_model,
    create_meta_model,
    get_training_callbacks,
    create_all_base_models,
    print_model_summary,
    save_model_weights,
    load_model_weights,
    unfreeze_layers,
    get_model_info
)

__all__ = [
    'GeneticAlgorithmEnsemble',
    'create_frame',
    'k_fold_split',
    'get_data_augmentation',
    'prepare_data_for_training',
    'get_class_names',
    'validate_dataset_structure',
    'print_dataset_info',
    'create_base_model',
    'create_meta_model',
    'get_training_callbacks',
    'create_all_base_models',
    'print_model_summary',
    'save_model_weights',
    'load_model_weights',
    'unfreeze_layers',
    'get_model_info'
]
