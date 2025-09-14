"""
Data utilities for cancer detection project.

This module provides utility functions for data loading, preprocessing,
and augmentation for the cancer detection system.
"""

import numpy as np
import pandas as pd
import glob
import os
from typing import Tuple, List
from tensorflow.keras.preprocessing.image import img_to_array, load_img, ImageDataGenerator
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from tensorflow.keras.utils import to_categorical


def create_frame(path: str, img_dim: Tuple[int, int, int]) -> pd.DataFrame:
    """
    Load and preprocess images from directory structure.
    
    Args:
        path: Path to the dataset directory
        img_dim: Target image dimensions (height, width, channels)
        
    Returns:
        DataFrame containing images and labels
    """
    train_imgs = []
    labels = []
    directories = os.listdir(path)
    
    for i, directory in enumerate(directories):
        if os.path.isdir(os.path.join(path, directory)):
            cur_path = os.path.join(path, directory, '*')
            image_files = glob.glob(cur_path)
            
            for img_path in image_files:
                if img_path.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    try:
                        img = img_to_array(load_img(img_path, target_size=img_dim[:2]))
                        train_imgs.append(img)
                        labels.append(i)
                    except Exception as e:
                        print(f"Error loading image {img_path}: {e}")
                        continue
    
    # Create DataFrame and shuffle
    df = pd.DataFrame(list(zip(train_imgs, labels)))
    df = df.sample(frac=1).reset_index(drop=True)
    
    return df


def k_fold_split(df: pd.DataFrame, n_splits: int = 5) -> pd.DataFrame:
    """
    Create k-fold cross-validation splits.
    
    Args:
        df: DataFrame containing images and labels
        n_splits: Number of folds for cross-validation
        
    Returns:
        DataFrame with kfold column added
    """
    df['kfold'] = -1
    y = df[1]  # Labels are in column 1
    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X=df, y=y)):
        df.loc[val_idx, 'kfold'] = fold
    
    return df


def get_data_augmentation() -> ImageDataGenerator:
    """
    Create data augmentation generator.
    
    Returns:
        ImageDataGenerator with augmentation parameters
    """
    return ImageDataGenerator(
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )


def prepare_data_for_training(df: pd.DataFrame, fold: int, num_classes: int) -> Tuple:
    """
    Prepare data for training and validation.
    
    Args:
        df: DataFrame with kfold column
        fold: Current fold number
        num_classes: Number of classes
        
    Returns:
        Tuple containing (train_imgs, train_labels, val_imgs, val_labels)
    """
    # Split data based on fold
    df_train = df[df['kfold'] != fold]
    df_val = df[df['kfold'] == fold]
    
    # Convert images to numpy arrays and normalize
    train_imgs = np.array(list(df_train[0])) / 255.0
    val_imgs = np.array(list(df_val[0])) / 255.0
    
    # Encode labels
    le = LabelEncoder()
    train_labels = to_categorical(le.fit_transform(df_train[1]), num_classes=num_classes)
    val_labels = to_categorical(le.transform(df_val[1]), num_classes=num_classes)
    
    return train_imgs, train_labels, val_imgs, val_labels


def get_class_names(path: str) -> List[str]:
    """
    Get class names from directory structure.
    
    Args:
        path: Path to the dataset directory
        
    Returns:
        List of class names
    """
    class_names = []
    for item in os.listdir(path):
        if os.path.isdir(os.path.join(path, item)):
            class_names.append(item)
    
    return sorted(class_names)


def validate_dataset_structure(path: str) -> bool:
    """
    Validate that the dataset has the correct structure.
    
    Args:
        path: Path to the dataset directory
        
    Returns:
        True if structure is valid, False otherwise
    """
    if not os.path.exists(path):
        print(f"Dataset path does not exist: {path}")
        return False
    
    # Check if there are subdirectories (classes)
    subdirs = [d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]
    
    if len(subdirs) < 2:
        print(f"Dataset must have at least 2 classes. Found: {len(subdirs)}")
        return False
    
    # Check if each subdirectory contains images
    for subdir in subdirs:
        subdir_path = os.path.join(path, subdir)
        image_files = [f for f in os.listdir(subdir_path) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        
        if len(image_files) == 0:
            print(f"No images found in class directory: {subdir}")
            return False
    
    print(f"Dataset validation successful. Found {len(subdirs)} classes.")
    return True


def print_dataset_info(path: str) -> None:
    """
    Print information about the dataset.
    
    Args:
        path: Path to the dataset directory
    """
    if not validate_dataset_structure(path):
        return
    
    class_names = get_class_names(path)
    total_images = 0
    
    print("\nDataset Information:")
    print("=" * 50)
    
    for class_name in class_names:
        class_path = os.path.join(path, class_name)
        image_files = [f for f in os.listdir(class_path) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        num_images = len(image_files)
        total_images += num_images
        print(f"Class '{class_name}': {num_images} images")
    
    print("=" * 50)
    print(f"Total classes: {len(class_names)}")
    print(f"Total images: {total_images}")
    print(f"Average images per class: {total_images / len(class_names):.1f}")
