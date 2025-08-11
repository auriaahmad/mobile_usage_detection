import cv2
import torch
import numpy as np
import os
from facenet_pytorch import MTCNN
from PIL import Image as PILImage

class FaceDetector:
    def __init__(self):
        # Check for GPU
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Initialize MTCNN face detector
        self.mtcnn = MTCNN(
            image_size=160, 
            margin=0, 
            min_face_size=20,
            thresholds=[0.6, 0.7, 0.7],  # P, R, O thresholds
            factor=0.709, 
            post_process=False,
            device=self.device,
            keep_all=True,  # Detect multiple faces
            selection_method='largest'  # Select largest face
        )
    
    def detect_face(self, image):
        """
        Detect face in image using PyTorch MTCNN
        Returns: (success, bbox, annotated_image)
        """
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = PILImage.fromarray(rgb_image)
        
        annotated_image = image.copy()
        bbox = None
        success = False
        
        try:
            # Detect faces
            boxes, probs = self.mtcnn.detect(pil_image)
            
            if boxes is not None and len(boxes) > 0:
                # Use the first (largest) face
                box = boxes[0]
                prob = probs[0]
                
                if prob > 0.9:  # High confidence threshold
                    x1, y1, x2, y2 = box.astype(int)
                    
                    # Ensure coordinates are within image bounds
                    h, w = image.shape[:2]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)
                    
                    # Draw green bounding box
                    cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(annotated_image, f'Face: {prob:.2f}', 
                               (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    
                    # Convert to YOLO format (normalized coordinates)
                    bbox = {
                        'x_center': (x1 + x2) / (2 * w),
                        'y_center': (y1 + y2) / (2 * h),
                        'width': (x2 - x1) / w,
                        'height': (y2 - y1) / h,
                        'confidence': float(prob)
                    }
                    success = True
        
        except Exception as e:
            print(f"Face detection error: {e}")
        
        if not success:
            # Draw red overlay if no face detected
            overlay = annotated_image.copy()
            cv2.rectangle(overlay, (0, 0), (annotated_image.shape[1], annotated_image.shape[0]), (0, 0, 255), -1)
            annotated_image = cv2.addWeighted(annotated_image, 0.8, overlay, 0.2, 0)
            cv2.putText(annotated_image, 'NO FACE DETECTED', 
                       (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        return success, bbox, annotated_image
    
    def save_annotation(self, bbox, class_id, image_path):
        """Save YOLO format annotation file"""
        if bbox is None:
            return False
        
        # Create annotation file path
        annotation_path = image_path.replace('.jpg', '.txt')
        
        try:
            with open(annotation_path, 'w') as f:
                # YOLO format: class_id x_center y_center width height
                f.write(f"{class_id} {bbox['x_center']:.6f} {bbox['y_center']:.6f} "
                       f"{bbox['width']:.6f} {bbox['height']:.6f}\n")
            return True
        except Exception as e:
            print(f"Error saving annotation: {e}")
            return False
    
    def create_classes_file(self, base_path, class_names):
        """Create classes.txt file with all class names"""
        annotations_dir = os.path.join(base_path, 'annotations')
        os.makedirs(annotations_dir, exist_ok=True)
        
        classes_path = os.path.join(annotations_dir, 'classes.txt')
        try:
            with open(classes_path, 'w') as f:
                for class_name in class_names:
                    f.write(f"{class_name}\n")
            return True
        except Exception as e:
            print(f"Error creating classes file: {e}")
            return False
    
    def get_class_id(self, session_folder_name, classes_file_path):
        """Get or create class ID for session folder"""
        # Read existing classes
        classes = []
        if os.path.exists(classes_file_path):
            with open(classes_file_path, 'r') as f:
                classes = [line.strip() for line in f.readlines()]
        
        # Check if class exists
        if session_folder_name in classes:
            return classes.index(session_folder_name)
        
        # Add new class
        classes.append(session_folder_name)
        
        # Update classes file
        with open(classes_file_path, 'w') as f:
            for class_name in classes:
                f.write(f"{class_name}\n")
        
        return len(classes) - 1