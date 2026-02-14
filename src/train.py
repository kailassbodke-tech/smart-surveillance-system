 """
Training Module
Handles YOLOv8 model training
"""

from ultralytics import YOLO
import torch
from pathlib import Path
import yaml

class ModelTrainer:
    def __init__(self, model_name='yolov8n.pt', data_yaml='../data/data.yaml'):
        self.model_name = model_name
        self.data_yaml = data_yaml
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        print(f"ModelTrainer initialized")
        print(f"Using device: {self.device}")
        
        # Check if data.yaml exists
        if not Path(data_yaml).exists():
            print(f"⚠️ Warning: {data_yaml} not found!")
            self.create_sample_yaml()
    
    def create_sample_yaml(self):
        """Create a sample data.yaml file"""
        yaml_content = """
path: ../data
train: train/images
val: val/images
nc: 6
names: ['person', 'car', 'truck', 'bus', 'motorcycle', 'bicycle']
"""
        with open(self.data_yaml, 'w') as f:
            f.write(yaml_content)
        print(f"✅ Created sample {self.data_yaml}")
    
    def train(self, epochs=10, batch_size=4, img_size=640):
        """Train the model"""
        print(f"\n🚀 Starting training for {epochs} epochs...")
        
        # Load model
        model = YOLO(self.model_name)
        
        # Train
        results = model.train(
            data=self.data_yaml,
            epochs=epochs,
            batch=batch_size,
            imgsz=img_size,
            device=self.device,
            project='../models',
            name='surveillance_model',
            exist_ok=True
        )
        
        print("✅ Training completed!")
        return model

def main():
    trainer = ModelTrainer()
    model = trainer.train(epochs=5)  # Quick test with 5 epochs

if __name__ == "__main__":
    main()
