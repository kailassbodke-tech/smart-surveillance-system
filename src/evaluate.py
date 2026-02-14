"""
Evaluation Module
Calculates model performance metrics
"""

from ultralytics import YOLO
from pathlib import Path

class ModelEvaluator:
    def __init__(self, model_path=None):
        """Initialize evaluator"""
        if model_path is None:
            # Find the latest trained model
            models_dir = Path('../models')
            if models_dir.exists():
                model_files = list(models_dir.rglob('weights/best.pt'))
                if model_files:
                    model_path = str(model_files[0])
        
        if model_path and Path(model_path).exists():
            self.model = YOLO(model_path)
            print(f"✅ Loaded model from: {model_path}")
        else:
            self.model = YOLO('yolov8n.pt')
            print("⚠️ Using pretrained model (no trained model found)")
    
    def evaluate(self, data_yaml='../data/data.yaml'):
        """Run evaluation"""
        print("\n📊 Evaluating model...")
        
        results = self.model.val(data=data_yaml)
        
        print("\n📈 Results:")
        print(f"Precision: {results.box.mp:.4f}")
        print(f"Recall: {results.box.mr:.4f}")
        print(f"mAP50: {results.box.map50:.4f}")
        print(f"mAP50-95: {results.box.map:.4f}")
        
        return results

def main():
    evaluator = ModelEvaluator()
    evaluator.evaluate()

if __name__ == "__main__":
    main()
