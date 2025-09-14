"""
Model utilities for cancer detection project.

This module provides utility functions for creating and managing
deep learning models for the cancer detection system.
"""

from typing import Tuple, List
from tensorflow.keras.models import Model
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNet, EfficientNetB0, InceptionV3
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau


def create_base_model(model_name: str, img_dim: Tuple[int, int, int], 
                     num_classes: int) -> Tuple[str, Model]:
    """
    Create a base model with transfer learning.
    
    Args:
        model_name: Name of the model ('MobileNet', 'EfficientNet', 'InceptionV3')
        img_dim: Image dimensions (height, width, channels)
        num_classes: Number of output classes
        
    Returns:
        Tuple containing (model_name, model_object)
    """
    # Create base model based on the specified architecture
    if model_name == 'MobileNet':
        base_model = MobileNet(include_top=False, weights='imagenet', 
                              input_shape=img_dim)
    elif model_name == 'EfficientNet':
        base_model = EfficientNetB0(include_top=False, weights='imagenet', 
                                   input_shape=img_dim)
    elif model_name == 'InceptionV3':
        base_model = InceptionV3(include_top=False, weights='imagenet', 
                                input_shape=img_dim)
    else:
        raise ValueError(f"Unknown model name: {model_name}. "
                        f"Supported models: MobileNet, EfficientNet, InceptionV3")
    
    # Freeze base model layers for transfer learning
    for layer in base_model.layers:
        layer.trainable = False
    
    # Add custom top layers
    x = layers.GlobalAveragePooling2D()(base_model.output)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(num_classes, activation='softmax')(x)
    
    # Create the final model
    model = Model(inputs=base_model.input, outputs=x)
    model.compile(optimizer='adam', 
                  loss='categorical_crossentropy', 
                  metrics=['accuracy'])
    
    return (model_name, model)


def create_meta_model(input_shape: int, num_classes: int) -> Model:
    """
    Create a meta-model for ensemble combination.
    
    Args:
        input_shape: Input shape for the meta-model
        num_classes: Number of output classes
        
    Returns:
        Meta-model object
    """
    input_layer = layers.Input(shape=(input_shape,))
    x = layers.Dense(128, activation='relu')(input_layer)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    output_layer = layers.Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=input_layer, outputs=output_layer)
    model.compile(optimizer='adam', 
                  loss='categorical_crossentropy', 
                  metrics=['accuracy'])
    
    return model


def get_training_callbacks(model_name: str, fold: int) -> List:
    """
    Get training callbacks for model training.
    
    Args:
        model_name: Name of the model
        fold: Current fold number
        
    Returns:
        List of callbacks
    """
    callbacks = [
        EarlyStopping(
            monitor='val_accuracy',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=f'models/{model_name}_fold_{fold}_best.h5',
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]
    
    return callbacks


def create_all_base_models(img_dim: Tuple[int, int, int], 
                          num_classes: int) -> List[Tuple[str, Model]]:
    """
    Create all base models for the ensemble.
    
    Args:
        img_dim: Image dimensions (height, width, channels)
        num_classes: Number of output classes
        
    Returns:
        List of tuples containing (model_name, model_object)
    """
    model_names = ['MobileNet', 'EfficientNet', 'InceptionV3']
    models = []
    
    for model_name in model_names:
        model = create_base_model(model_name, img_dim, num_classes)
        models.append(model)
        print(f"Created {model_name} model with {model[1].count_params()} parameters")
    
    return models


def print_model_summary(models: List[Tuple[str, Model]]) -> None:
    """
    Print summary information for all models.
    
    Args:
        models: List of tuples containing (model_name, model_object)
    """
    print("\nModel Summary:")
    print("=" * 60)
    
    total_params = 0
    for model_name, model in models:
        params = model.count_params()
        total_params += params
        print(f"{model_name:15} | Parameters: {params:>10,}")
    
    print("=" * 60)
    print(f"{'Total':15} | Parameters: {total_params:>10,}")
    print("=" * 60)


def save_model_weights(models: List[Tuple[str, Model]], fold: int) -> None:
    """
    Save model weights for a specific fold.
    
    Args:
        models: List of tuples containing (model_name, model_object)
        fold: Current fold number
    """
    import os
    
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    for model_name, model in models:
        filename = f'models/{model_name}_fold_{fold}_weights.h5'
        model.save_weights(filename)
        print(f"Saved {model_name} weights to {filename}")


def load_model_weights(models: List[Tuple[str, Model]], fold: int) -> None:
    """
    Load model weights for a specific fold.
    
    Args:
        models: List of tuples containing (model_name, model_object)
        fold: Current fold number
    """
    import os
    
    for model_name, model in models:
        filename = f'models/{model_name}_fold_{fold}_weights.h5'
        if os.path.exists(filename):
            model.load_weights(filename)
            print(f"Loaded {model_name} weights from {filename}")
        else:
            print(f"Weights file not found: {filename}")


def unfreeze_layers(model: Model, num_layers: int = 10) -> None:
    """
    Unfreeze the last N layers of a model for fine-tuning.
    
    Args:
        model: Model to unfreeze layers for
        num_layers: Number of layers to unfreeze from the end
    """
    # Get the total number of layers
    total_layers = len(model.layers)
    
    # Unfreeze the last num_layers
    for layer in model.layers[-num_layers:]:
        layer.trainable = True
    
    print(f"Unfroze last {num_layers} layers for fine-tuning")


def get_model_info(model: Model) -> dict:
    """
    Get information about a model.
    
    Args:
        model: Model to get information for
        
    Returns:
        Dictionary containing model information
    """
    info = {
        'total_layers': len(model.layers),
        'trainable_layers': sum(1 for layer in model.layers if layer.trainable),
        'non_trainable_layers': sum(1 for layer in model.layers if not layer.trainable),
        'total_parameters': model.count_params(),
        'input_shape': model.input_shape,
        'output_shape': model.output_shape
    }
    
    return info
