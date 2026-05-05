"""
OLSFED Dataset Loader
Handles the archive/database-OLSFED dataset with class-based folder structure
"""
import os
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import glob


class OLSFEDDataset(Dataset):
    """
    Dataset class for OLSFED (Online Learning System For Emotional Detection)
    - Class folders: CO (Confused), DI (Disengaged), HA (Happy), NE (Neutral), TR (Tired)
    """
    
    CLASS_MAP = {
        'CO': 0,  # Confused
        'DI': 1,  # Disengaged
        'HA': 2,  # Happy
        'NE': 3,  # Neutral
        'TR': 4,  # Tired
    }
    
    CLASS_NAMES = ['Confused', 'Disengaged', 'Happy', 'Neutral', 'Tired']
    
    def __init__(self, data_dir, image_size=224, transform=None, test=False):
        """
        Initialize the dataset
        
        Args:
            data_dir: Path to dataset directory
            image_size: Size of images (224x224)
            transform: Image transformations
            test: If True, use all data; if False, use train/val split
        """
        self.data_dir = data_dir
        self.image_size = image_size
        self.transform = transform
        self.image_paths = []
        self.labels = []
        
        # Load all images from class folders
        for class_abbr, class_idx in self.CLASS_MAP.items():
            class_dir = os.path.join(data_dir, class_abbr)
            if os.path.exists(class_dir):
                image_files = glob.glob(os.path.join(class_dir, '*.jpg'))
                print(f"  {class_abbr} ({self.CLASS_NAMES[class_idx]}): {len(image_files)} images", flush=True)
                
                for img_file in image_files:
                    self.image_paths.append(img_file)
                    self.labels.append(class_idx)
        
        print(f"\nTotal images loaded: {len(self.image_paths)}")
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        """Get a single image and its label"""
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load image
        try:
            image = Image.open(img_path).convert('RGB')
            image = image.resize((self.image_size, self.image_size), Image.LANCZOS)
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a dummy image on error
            image = Image.new('RGB', (self.image_size, self.image_size))
        
        if self.transform:
            image = self.transform(image)
        else:
            image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        
        return image, label


class OLSFEDSubset:
    """Subset of OLSFED dataset"""
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = indices
        # Store labels for this subset
        self._labels = np.array([dataset.labels[i] for i in indices])
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        dataset_idx = self.indices[idx]
        image, label = self.dataset[dataset_idx]
        
        # Apply transform if set
        if self.dataset.transform:
            image = self.dataset.transform(image)
        
        return image, label


class OLSFEDDataModule:
    """Data module for OLSFED dataset with train/val/test splits"""
    
    def __init__(self, data_dir="./archive/database-OLSFED", 
                 image_size=224, 
                 batch_size=32,
                 train_split=0.70, 
                 val_split=0.15,
                 test_split=0.15,
                 transform=None,
                 num_workers=0):
        """
        Initialize data module
        
        Args:
            data_dir: Path to dataset directory
            image_size: Image size
            batch_size: Batch size
            train_split: Training split ratio
            val_split: Validation split ratio
            test_split: Testing split ratio
            transform: Image transformations
            num_workers: Number of workers for dataloader
        """
        self.data_dir = data_dir
        self.image_size = image_size
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.transform = transform
        
        # Create full dataset first to get all images
        full_dataset = OLSFEDDataset(data_dir, image_size, transform=None)
        
        # Create train/val/test indices
        indices = np.arange(len(full_dataset))
        labels_array = np.array(full_dataset.labels)
        
        # First split: train+val vs test
        train_val_idx, test_idx = train_test_split(
            indices, 
            test_size=test_split,
            random_state=42,
            stratify=labels_array
        )
        
        # Second split: train vs val from train+val
        train_val_labels = labels_array[train_val_idx]
        train_idx, val_idx = train_test_split(
            train_val_idx,
            test_size=val_split / (train_split + val_split),
            random_state=42,
            stratify=train_val_labels
        )
        
        # Create subset datasets
        self.train_dataset = self._create_subset(full_dataset, train_idx)
        self.val_dataset = self._create_subset(full_dataset, val_idx)
        self.test_dataset = self._create_subset(full_dataset, test_idx)
        
        # Store full dataset for accessing paths
        self._full_dataset = full_dataset
        
        print(f"\nDataset splits:")
        print(f"  Train: {len(self.train_dataset)} images")
        print(f"  Val: {len(self.val_dataset)} images")
        print(f"  Test: {len(self.test_dataset)} images")
    
    @staticmethod
    def _create_subset(dataset, indices):
        """Create a subset with specific indices"""
        return OLSFEDSubset(dataset, indices)
    
    def get_train_loader(self):
        """Get training dataloader"""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def get_val_loader(self):
        """Get validation dataloader"""
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def get_test_loader(self):
        """Get test dataloader"""
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    @property
    def train_labels(self):
        """Get training labels"""
        return self.train_dataset._labels
    
    @property
    def val_labels(self):
        """Get validation labels"""
        return self.val_dataset._labels
    
    @property
    def test_labels(self):
        """Get test labels"""
        return self.test_dataset._labels
    
    @property
    def class_weights(self):
        """Compute class weights for weighted loss (to handle imbalanced classes)"""
        train_labels = self.train_labels
        n_samples = len(train_labels)
        n_classes = len(np.unique(train_labels))
        
        weights = []
        for c in range(n_classes):
            n_class_samples = np.sum(train_labels == c)
            weight = n_samples / (n_class_samples * n_classes)
            weights.append(weight)
        
        return torch.tensor(weights, dtype=torch.float32)
    
    @property
    def test_paths(self):
        """Get test image paths for XAI visualization"""
        test_indices = self.test_dataset.indices
        return [self._full_dataset.image_paths[i] for i in test_indices]


# Test the dataset
if __name__ == "__main__":
    print("Loading OLSFED Dataset...")
    dm = OLSFEDDataModule(
        data_dir="./archive/database-OLSFED",
        batch_size=32
    )
    
    print("\nSample batch from train loader:")
    train_loader = dm.get_train_loader()
    images, labels = next(iter(train_loader))
    print(f"  Images shape: {images.shape}")
    print(f"  Labels: {labels}")
    print(f"  Label names: {[OLSFEDDataset.CLASS_NAMES[l.item()] for l in labels[:5]]}")
