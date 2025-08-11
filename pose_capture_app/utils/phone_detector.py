import cv2
import torch
import numpy as np
from ultralytics import YOLO
import warnings

class PhoneDetector:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Phone Detection using device: {self.device}")
        
        # Suppress PyTorch warnings
        warnings.filterwarnings("ignore", category=FutureWarning)
        
        # Use YOLOv8 pre-trained on COCO (includes cell phone class)
        try:
            self.model = YOLO('yolov8n.pt')
        except Exception as e:
            print(f"Error loading YOLO model: {e}")
            # Create simple fallback for testing
            self.model = None
        
        # COCO class IDs for phones/electronics
        self.phone_classes = [67]  # 67 = 'cell phone' in COCO dataset
        
        self.confidence_threshold = 0.5
    
    def detect_phones(self, frame):
        """
        Detect mobile phones in frame
        Returns: List of phone detections with bounding boxes
        """
        try:
            if self.model is None:
                return []  # Return empty if model failed to load
                
            # Run YOLO detection
            results = self.model(frame, conf=self.confidence_threshold, verbose=False)
            
            phone_detections = []
            
            if results and len(results) > 0:
                boxes = results[0].boxes
                
                if boxes is not None:
                    for box in boxes:
                        class_id = int(box.cls[0].cpu().numpy())
                        
                        # Only keep phone detections
                        if class_id in self.phone_classes:
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                            confidence = box.conf[0].cpu().numpy()
                            
                            detection = {
                                'bbox': (int(x1), int(y1), int(x2), int(y2)),
                                'confidence': float(confidence),
                                'center': (int((x1 + x2) / 2), int((y1 + y2) / 2)),
                                'class_name': 'mobile_phone'
                            }
                            
                            phone_detections.append(detection)
            
            return phone_detections
            
        except Exception as e:
            print(f"Phone detection error: {e}")
            return []
    
    def draw_phone_detections(self, frame, detections):
        """Draw phone detection boxes on frame"""
        annotated_frame = frame.copy()
        
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            confidence = detection['confidence']
            
            # Draw red box for phones
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(annotated_frame, f"Phone: {confidence:.2f}", 
                       (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        return annotated_frame