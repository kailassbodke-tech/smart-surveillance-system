# Smart Surveillance System using YOLOv8 
 
Real-time object detection system for surveillance applications. Detects persons and vehicles from live video streams. 
 
## ?? Features 
- Real-time person and vehicle detection 
- YOLOv8 deep learning model 
- Live webcam/video processing 
- Performance metrics (Precision, Recall, F1-Score, mAP) 
- Custom dataset training support 
 
## ?? Quick Start 
 
### Prerequisites 
- Python 3.8+ 
- Webcam (for real-time detection) 
 
### Installation 
```bash 
git clone https://github.com/YOUR_USERNAME/smart-surveillance-system.git 
cd smart-surveillance-system 
python -m venv venv 
.\venv\Scripts\activate  # On Windows 
pip install -r requirements.txt 
``` 
 
### Run Surveillance System 
```bash 
python src/surveillance_system.py 
``` 
 
## ?? Project Structure 
``` 
smart_surveillance/ 
ÃÄÄ src/              # Source code 
³   ÃÄÄ surveillance_system.py 
³   ÃÄÄ train.py 
³   ÃÄÄ evaluate.py 
³   ÀÄÄ data_preparation.py 
ÃÄÄ models/           # Trained models 
ÃÄÄ data/             # Dataset 
ÃÄÄ requirements.txt  # Dependencies 
ÀÄÄ README.md         # This file 
``` 
 
## ?? Model Performance 
The YOLOv8n model achieves: 
- Precision: ~0.85 
- Recall: ~0.79 
- mAP50: ~0.83 
 
## ?? Docker Support 
```bash 
docker build -t smart-surveillance . 
docker run -it --device /dev/video0 smart-surveillance 
``` 
 
## ?? License 
MIT 
