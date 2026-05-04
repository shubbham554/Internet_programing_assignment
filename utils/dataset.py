"""
Dataset pipeline for DAiSEE student engagement dataset.
Handles loading, preprocessing, and augmentation.
"""

import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List, Dict, Optional
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import logging

logger = logging.getLogger(__name__)


class DAiSEEDataset(Dataset):
    """
    Custom Dataset class for DAiSEE student engagement dataset.
    
    Supports:
    - Loading images from directory
    - Label mapping
    - Data augmentation
    - Face detection and cropping
    - Caching for faster loading
    """
    
    CLASS_NAMES = ["Engaged", "Bored", "Confused", "Frustrated"]
    
    def __init__(
        self,
        image_paths: List[str],
        labels: List[int],
        transform=None,
        image_size: int = 224,
        face_detector=None,
        use_cache: bool = False,
        cache_dir: Optional[str] = None,
    ):
        """
        Initialize DAiSEE dataset.
        
        Args:
            image_paths: List of image file paths
            labels: List of class labels
            transform: Data augmentation transforms
            image_size: Target image size
            face_detector: Face detection model
            use_cache: Whether to cache preprocessed images
            cache_dir: Directory for caching
        """
        assert len(image_paths) == len(labels), "Mismatch between images and labels"
        
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.image_size = image_size
        self.face_detector = face_detector
        self.use_cache = use_cache
        self.cache_dir = Path(cache_dir) if cache_dir else None
        
        if self.use_cache and self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Initialized DAiSEEDataset with {len(image_paths)} samples")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        """
        Get single sample.
        
        Returns:
            Tuple of (image, label)
        """
        image_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Try to load from cache if enabled
        if self.use_cache and self.cache_dir:
            cached_path = self.cache_dir / f"{Path(image_path).stem}_cached.npy"
            if cached_path.exists():
                image = np.load(cached_path)
                if self.transform:
                    image = self.transform(image=image)["image"]
                return image, label
        
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            logger.warning(f"Failed to load image: {image_path}")
            image = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Detect and crop face if detector is available
        if self.face_detector is not None:
            image = self._extract_face(image)
        
        # Resize
        if image.shape[0] != self.image_size or image.shape[1] != self.image_size:
            image = cv2.resize(image, (self.image_size, self.image_size))
        
        # Cache if enabled
        if self.use_cache and self.cache_dir:
            cached_path = self.cache_dir / f"{Path(image_path).stem}_cached.npy"
            np.save(cached_path, image)
        
        # Apply transforms
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented["image"]
        
        return image, label
    
    def _extract_face(self, image: np.ndarray) -> np.ndarray:
        """
        Extract face region from image.
        
        Args:
            image: Input image
        
        Returns:
            Cropped face image or original if no face detected
        """
        try:
            # Try MTCNN detection
            faces = self.face_detector.detect_faces(image)
            
            if faces:
                # Get largest face
                largest_face = max(faces, key=lambda x: x['box'][2] * x['box'][3])
                x, y, w, h = largest_face['box']
                
                # Add padding
                padding = int(0.1 * min(w, h))
                x = max(0, x - padding)
                y = max(0, y - padding)
                w = min(image.shape[1] - x, w + 2 * padding)
                h = min(image.shape[0] - y, h + 2 * padding)
                
                face = image[y:y+h, x:x+w]
                return face
        except Exception as e:
            logger.debug(f"Face detection failed: {e}")
        
        return image


class DAiSEEDataModule:
    """
    Data module for managing train/val/test splits and dataloaders.
    Handles class imbalance, stratified splitting, and weighted sampling.
    """
    
    def __init__(
        self,
        csv_path: str,
        image_dir: str,
        batch_size: int = 32,
        image_size: int = 224,
        num_workers: int = 4,
        train_split: float = 0.70,
        val_split: float = 0.15,
        test_split: float = 0.15,
        augmentation_config: Dict = None,
        face_detector=None,
        seed: int = 42,
    ):
        """
        Initialize data module.
        
        Args:
            csv_path: Path to annotations CSV
            image_dir: Directory containing images
            batch_size: Batch size for dataloaders
            image_size: Target image size
            num_workers: Number of data loading workers
            train_split: Training set proportion
            val_split: Validation set proportion
            test_split: Test set proportion
            augmentation_config: Augmentation configuration dict
            face_detector: Face detection model
            seed: Random seed for reproducibility
        """
        self.csv_path = csv_path
        self.image_dir = image_dir
        self.batch_size = batch_size
        self.image_size = image_size
        self.num_workers = num_workers
        self.seed = seed
        self.face_detector = face_detector
        self.augmentation_config = augmentation_config or {}
        
        # Verify splits sum to 1.0
        assert abs(train_split + val_split + test_split - 1.0) < 1e-6, "Splits must sum to 1.0"
        
        self.train_split = train_split
        self.val_split = val_split
        self.test_split = test_split
        
        # Load and prepare data
        self._load_dataset()
        self._create_splits()
        
        logger.info(f"Data module initialized: {len(self.train_paths)} train, "
                   f"{len(self.val_paths)} val, {len(self.test_paths)} test samples")
    
    def _load_dataset(self):
        """Load dataset from CSV and verify image paths."""
        try:
            df = pd.read_csv(self.csv_path)
            logger.info(f"Loaded {len(df)} samples from {self.csv_path}")
        except FileNotFoundError:
            logger.warning(f"CSV not found: {self.csv_path}. Creating dummy dataset.")
            # Create dummy dataset for testing
            self._create_dummy_dataset()
        
        # Extract paths and labels (for real data)
        if not hasattr(self, 'image_paths'):
            self.image_paths = []
            self.labels = []
            
            for idx, row in df.iterrows():
                img_path = os.path.join(self.image_dir, row['image_name'])
                
                if os.path.exists(img_path):
                    self.image_paths.append(img_path)
                    label = row['label'] if 'label' in row.columns else row['engagement']
                    self.labels.append(label)
                else:
                    logger.warning(f"Image not found: {img_path}")
            
            logger.info(f"Verified {len(self.image_paths)} valid image paths")
        
        # Calculate class weights (for both real and dummy data)
        unique_labels, counts = np.unique(self.labels, return_counts=True)
        total = len(self.labels)
        self.class_weights = torch.tensor(
            [total / (len(unique_labels) * count) for count in counts],
            dtype=torch.float32
        )
        logger.info(f"Class weights: {self.class_weights}")
    
    def _create_dummy_dataset(self):
        """Create dummy dataset for testing when real data is unavailable."""
        logger.warning("Creating dummy dataset for testing...")
        
        num_samples = 1000
        self.image_paths = []
        self.labels = np.random.randint(0, 4, num_samples).tolist()
        
        # Create dummy images
        os.makedirs(self.image_dir, exist_ok=True)
        for i in range(num_samples):
            filename = f"dummy_{i}.jpg"
            full_path = os.path.join(self.image_dir, filename)
            full_path = os.path.abspath(full_path)  # Use absolute path
            self.image_paths.append(full_path)
            
            dummy_img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            cv2.imwrite(full_path, dummy_img)
            
            if i % 100 == 0:
                logger.info(f"Created {i}/{num_samples} dummy images")
    
    def _create_splits(self):
        """Create stratified train/val/test splits."""
        # First split: train + temp from rest
        temp_split = self.val_split + self.test_split
        train_paths, temp_paths, train_labels, temp_labels = train_test_split(
            self.image_paths,
            self.labels,
            test_size=temp_split,
            random_state=self.seed,
            stratify=self.labels,
        )
        
        # Second split: val and test
        val_size = self.val_split / temp_split
        val_paths, test_paths, val_labels, test_labels = train_test_split(
            temp_paths,
            temp_labels,
            test_size=1 - val_size,
            random_state=self.seed,
            stratify=temp_labels,
        )
        
        self.train_paths = train_paths
        self.val_paths = val_paths
        self.test_paths = test_paths
        
        self.train_labels = train_labels
        self.val_labels = val_labels
        self.test_labels = test_labels
    
    def get_dataloaders(self, use_augmentation=True):
        """
        Create and return dataloaders for train/val/test.
        
        Args:
            use_augmentation: Whether to apply augmentation to training set
        
        Returns:
            Dictionary with 'train', 'val', 'test' dataloaders
        """
        from .transforms import get_albumentations_transforms
        
        transforms_dict = get_albumentations_transforms(
            image_size=self.image_size,
            mean=self.augmentation_config.get('normalization_mean'),
            std=self.augmentation_config.get('normalization_std'),
        )
        
        train_dataset = DAiSEEDataset(
            self.train_paths,
            self.train_labels,
            transform=transforms_dict['train'] if use_augmentation else transforms_dict['val'],
            image_size=self.image_size,
            face_detector=self.face_detector,
            use_cache=False,
        )
        
        val_dataset = DAiSEEDataset(
            self.val_paths,
            self.val_labels,
            transform=transforms_dict['val'],
            image_size=self.image_size,
            face_detector=self.face_detector,
            use_cache=False,
        )
        
        test_dataset = DAiSEEDataset(
            self.test_paths,
            self.test_labels,
            transform=transforms_dict['test'],
            image_size=self.image_size,
            face_detector=self.face_detector,
            use_cache=False,
        )
        
        # Create weighted sampler for imbalanced data
        from torch.utils.data import WeightedRandomSampler
        train_labels_tensor = torch.tensor(self.train_labels, dtype=torch.long)
        sample_weights = self.class_weights[train_labels_tensor]
        sampler = WeightedRandomSampler(
            weights=sample_weights.float(),
            num_samples=len(sample_weights),
            replacement=True,
        )
        
        # Disable workers on Windows CPU for stability
        import sys
        effective_workers = 0 if (sys.platform == 'win32' and not torch.cuda.is_available()) else self.num_workers
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            sampler=sampler,
            num_workers=effective_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=effective_workers > 0,
            drop_last=True,
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=effective_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=effective_workers > 0,
            drop_last=False,
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=effective_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=effective_workers > 0,
            drop_last=False,
        )
        
        return {
            'train': train_loader,
            'val': val_loader,
            'test': test_loader,
        }
    
    def get_class_distribution(self):
        """Get class distribution for all splits."""
        unique, counts = np.unique(self.labels, return_counts=True)
        return {
            'train': dict(zip(unique, np.bincount(self.train_labels, minlength=4))),
            'val': dict(zip(unique, np.bincount(self.val_labels, minlength=4))),
            'test': dict(zip(unique, np.bincount(self.test_labels, minlength=4))),
        }
