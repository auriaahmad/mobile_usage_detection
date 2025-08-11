import torch
import cv2
import numpy as np
from facenet_pytorch import InceptionResnetV1
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import os
from datetime import datetime

class FaceRecognitionSystem:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Face Recognition using device: {self.device}")
        
        # Fix PyTorch 2.6 weights loading issue
        try:
            # Allow facenet_pytorch globals for safe loading
            torch.serialization.add_safe_globals([
                'facenet_pytorch.models.inception_resnet_v1.InceptionResnetV1',
                'torch.nn.modules.linear.Linear',
                'torch.nn.modules.conv.Conv2d',
                'torch.nn.modules.batchnorm.BatchNorm2d',
                'torch.nn.modules.activation.ReLU',
                'torch.nn.modules.pooling.MaxPool2d',
                'torch.nn.modules.dropout.Dropout'
            ])
        except:
            pass
        
        # Load pre-trained FaceNet model
        try:
            self.facenet = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)
        except Exception as e:
            print(f"Error loading FaceNet: {e}")
            # Fallback: try with weights_only=False
            import torch as torch_module
            original_load = torch_module.load
            torch_module.load = lambda *args, **kwargs: original_load(*args, **{**kwargs, 'weights_only': False})
            self.facenet = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)
            torch_module.load = original_load  # Restore original
        
        # Database of known faces
        self.face_database = {}  # {person_name: [embeddings]}
        self.database_path = "face_database.pkl"
        self.load_database()
    
    def get_face_embedding(self, face_image):
        """Convert face image to embedding vector"""
        try:
            # Resize to 160x160 (FaceNet input size)
            face = cv2.resize(face_image, (160, 160))
            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            
            # Normalize to [-1, 1]
            face = (face - 127.5) / 127.5
            
            # Convert to tensor
            face_tensor = torch.FloatTensor(face).permute(2, 0, 1).unsqueeze(0).to(self.device)
            
            # Get embedding
            with torch.no_grad():
                embedding = self.facenet(face_tensor)
                embedding = embedding.cpu().numpy().flatten()
            
            return embedding
        except Exception as e:
            print(f"Error getting face embedding: {e}")
            return None
    
    def recognize_face(self, face_image, threshold=0.6):
        """Recognize a face and return identity + confidence"""
        embedding = self.get_face_embedding(face_image)
        if embedding is None:
            return "Unknown", 0.0
        
        best_match = "Unknown"
        best_similarity = 0.0
        
        # Compare with all known faces
        for person_name, stored_embeddings in self.face_database.items():
            for stored_embedding in stored_embeddings:
                similarity = cosine_similarity([embedding], [stored_embedding])[0][0]
                
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match = person_name
        
        # Only return match if above threshold
        if best_similarity > threshold:
            return best_match, best_similarity
        else:
            return "Unknown", best_similarity
    
    def recognize_faces_from_detections(self, frame, face_detections):
        """Recognize faces from face detection results"""
        recognized_faces = []
        
        for detection in face_detections:
            if detection['detected'] and detection['bbox']:
                # Extract face region using bbox
                bbox = detection['bbox']
                h, w = frame.shape[:2]
                
                # Convert normalized coordinates to pixel coordinates
                x_center, y_center, width, height = bbox['x_center'], bbox['y_center'], bbox['width'], bbox['height']
                x1 = int((x_center - width/2) * w)
                y1 = int((y_center - height/2) * h)
                x2 = int((x_center + width/2) * w)
                y2 = int((y_center + height/2) * h)
                
                # Ensure coordinates are within image bounds
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                
                # Extract face crop
                face_crop = frame[y1:y2, x1:x2]
                
                if face_crop.size > 0:
                    # Recognize face
                    identity, confidence = self.recognize_face(face_crop)
                    
                    recognized_face = {
                        'bbox': (x1, y1, x2, y2),
                        'center': ((x1 + x2) // 2, (y1 + y2) // 2),
                        'identity': identity,
                        'confidence': confidence,
                        'original_detection': detection
                    }
                    
                    recognized_faces.append(recognized_face)
        
        return recognized_faces
    
    def process_captured_session(self, session_folder):
        """Process all captured images from a session and add to database"""
        person_name = os.path.basename(session_folder)
        face_images = []
        
        # Load all annotated face images from session
        poses = ["front", "left", "right", "up", "down"]
        
        for pose in poses:
            pose_folder = os.path.join(session_folder, pose)
            if os.path.exists(pose_folder):
                
                # Get all original images (not annotated ones)
                image_files = [f for f in os.listdir(pose_folder) 
                              if f.endswith('.jpg') and not f.endswith('_annotated.jpg')]
                
                for image_file in image_files:
                    image_path = os.path.join(pose_folder, image_file)
                    annotation_path = image_path.replace('.jpg', '.txt')
                    
                    # Only process images that have face annotations
                    if os.path.exists(annotation_path):
                        image = cv2.imread(image_path)
                        
                        # Read YOLO annotation to crop face
                        face_crop = self.crop_face_from_annotation(image, annotation_path)
                        if face_crop is not None:
                            face_images.append(face_crop)
        
        # Add to database
        if face_images:
            success = self.add_person_to_database(person_name, face_images)
            print(f"Processed {len(face_images)} face crops for {person_name}")
            return success
        return False
    
    def add_person_to_database(self, person_name, face_images):
        """Add a person to the face database with multiple face images"""
        embeddings = []
        
        for face_image in face_images:
            embedding = self.get_face_embedding(face_image)
            if embedding is not None:
                embeddings.append(embedding)
        
        if embeddings:
            if person_name not in self.face_database:
                self.face_database[person_name] = []
            self.face_database[person_name].extend(embeddings)
            
            print(f"Added {len(embeddings)} face embeddings for {person_name}")
            self.save_database()
            return True
        return False
    
    def crop_face_from_annotation(self, image, annotation_path):
        """Crop face from image using YOLO annotation"""
        try:
            with open(annotation_path, 'r') as f:
                line = f.readline().strip()
                if line:
                    parts = line.split()
                    x_center, y_center, width, height = map(float, parts[1:5])
                    
                    # Convert normalized coordinates to pixel coordinates
                    h, w = image.shape[:2]
                    x1 = int((x_center - width/2) * w)
                    y1 = int((y_center - height/2) * h)
                    x2 = int((x_center + width/2) * w)
                    y2 = int((y_center + height/2) * h)
                    
                    # Ensure coordinates are within image bounds
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)
                    
                    # Crop face
                    face_crop = image[y1:y2, x1:x2]
                    return face_crop
        except Exception as e:
            print(f"Error cropping face: {e}")
        return None
    
    def save_database(self):
        """Save face database to disk"""
        try:
            with open(self.database_path, 'wb') as f:
                pickle.dump(self.face_database, f)
        except Exception as e:
            print(f"Error saving database: {e}")
    
    def load_database(self):
        """Load face database from disk"""
        try:
            if os.path.exists(self.database_path):
                with open(self.database_path, 'rb') as f:
                    self.face_database = pickle.load(f)
                print(f"Loaded face database with {len(self.face_database)} people")
        except Exception as e:
            print(f"Error loading database: {e}")
            self.face_database = {}
    
    def get_database_stats(self):
        """Get statistics about the face database"""
        stats = {}
        total_faces = 0
        
        for person_name, embeddings in self.face_database.items():
            count = len(embeddings)
            stats[person_name] = count
            total_faces += count
        
        return stats, total_faces