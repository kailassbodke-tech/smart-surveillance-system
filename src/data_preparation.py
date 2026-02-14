 """
Data Preparation Module
Handles dataset loading and preprocessing
"""

import os
import cv2
import numpy as np
from pathlib import Path
import random
import shutil
from tqdm import tqdm

class DataPreparator:
    def __init__(self, data_dir='../data'):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / 'raw'
        self.annotated_dir = self.data_dir / 'annotated'
        self.train_dir = self.data_dir / 'train'
        self.val_dir = self.data_dir / 'val'
        
        # Create directories
        for dir_path in [self.raw_dir, self.annotated_dir, 
                        self.train_dir / 'images', self.train_dir / 'labels',
                        self.val_dir / 'images', self.val_dir / 'labels']:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        print(f"DataPreparator initialized with data directory: {data_dir}")
    
    def create_sample_data(self, num_samples=100):
        """Create synthetic sample images for testing"""
        print(f"Creating {num_samples} sample images...")
        
        for i in tqdm(range(num_samples)):
            # Create blank image
            img = np.zeros((640, 640, 3), dtype=np.uint8)
            
            # Draw random rectangles (simulating objects)
            num_objects = random.randint(1, 4)
            for j in range(num_objects):
                x1 = random.randint(50, 550)
                y1 = random.randint(50, 550)
                x2 = x1 + random.randint(30, 100)
                y2 = y1 + random.randint(30, 100)
                color = (random.randint(0,255), random.randint(0,255), random.randint(0,255))
                cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
                
                # Add label
                cv2.putText(img, f"obj{j}", (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
            
            # Save image
            cv2.imwrite(str(self.annotated_dir / f"sample_{i:04d}.jpg"), img)
        
        print(f"✅ Created {num_samples} sample images in {self.annotated_dir}")
    
    def split_data(self, train_ratio=0.8):
        """Split data into training and validation sets"""
        print(f"Splitting data with train ratio: {train_ratio}")
        
        # Get all images
        images = list(self.annotated_dir.glob('*.jpg'))
        random.shuffle(images)
        
        # Split
        split_idx = int(len(images) * train_ratio)
        train_images = images[:split_idx]
        val_images = images[split_idx:]
        
        # Copy to train folder
        for img in tqdm(train_images, desc="Copying training data"):
            dst = self.train_dir / 'images' / img.name
            shutil.copy2(img, dst)
        
        # Copy to val folder
        for img in tqdm(val_images, desc="Copying validation data"):
            dst = self.val_dir / 'images' / img.name
            shutil.copy2(img, dst)
        
        print(f"✅ Training images: {len(train_images)}")
        print(f"✅ Validation images: {len(val_images)}")

def main():
    preparator = DataPreparator()
    preparator.create_sample_data(50)  # Create 50 sample images
    preparator.split_data()

if __name__ == "__main__":
    main()
