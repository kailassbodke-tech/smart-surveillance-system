import cv2
from ultralytics import YOLO
import torch
import numpy as np
from pathlib import Path

class SurveillanceSystem:
    def __init__(self, model_path=None, conf_threshold=0.5):
        """Initialize the surveillance system"""
        self.conf_threshold = conf_threshold
        
        # Load model
        if model_path and Path(model_path).exists():
            self.model = YOLO(model_path)
            print(f"✅ Loaded custom model from: {model_path}")
        else:
            self.model = YOLO('yolov8n.pt')
            print("✅ Loaded pretrained YOLOv8n model")
        
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"✅ Using device: {self.device}")
        
        # Class names and colors
        self.class_names = ['person', 'car', 'truck', 'bus', 'motorcycle', 'bicycle']
        self.colors = np.random.randint(0, 255, size=(len(self.class_names), 3))
        
        # Video capture
        self.cap = None
        print("✅ Surveillance System initialized successfully!")
    
    def start_webcam(self, camera_id=0):
        """Start webcam capture"""
        self.cap = cv2.VideoCapture(camera_id)
        if not self.cap.isOpened():
            print("❌ Could not open webcam")
            return False
        print("✅ Webcam started successfully")
        return True
    
    def process_frame(self, frame):
        """Process a single frame with YOLO detection"""
        # Run detection
        results = self.model(frame)[0]
        
        # Draw boxes
        if results.boxes is not None:
            for box in results.boxes:
                # Get box coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                
                if conf > self.conf_threshold and cls < len(self.class_names):
                    # Draw rectangle
                    color = self.colors[cls].tolist()
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    
                    # Draw label with confidence
                    label = f"{self.class_names[cls]}: {conf:.2f}"
                    cv2.putText(frame, label, (x1, y1-10), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return frame
    
    def run(self):
        """Main loop for real-time detection"""
        if self.cap is None:
            if not self.start_webcam():
                return
        
        print("\n" + "="*50)
        print("🚀 SURVEILLANCE SYSTEM RUNNING")
        print("="*50)
        print("📹 Webcam feed active")
        print("🎯 Detecting: person, car, truck, bus, motorcycle, bicycle")
        print("❌ Press 'q' to quit")
        print("="*50 + "\n")
        
        while True:
            # Read frame
            ret, frame = self.cap.read()
            if not ret:
                print("❌ Failed to grab frame")
                break
            
            # Process frame with YOLO
            frame = self.process_frame(frame)
            
            # Add info text
            cv2.putText(frame, "Smart Surveillance System", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, "Press 'q' to quit", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Show frame
            cv2.imshow('Smart Surveillance System', frame)
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        self.cap.release()
        cv2.destroyAllWindows()
        print("\n🛑 Surveillance system stopped")

def main():
    """Main function"""
    print("\n🔧 Initializing Smart Surveillance System...")
    system = SurveillanceSystem()
    system.run()

if __name__ == "__main__":
    main()
