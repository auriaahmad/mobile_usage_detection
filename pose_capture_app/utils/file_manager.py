import os
import cv2
from datetime import datetime

class FileManager:
    def __init__(self):
        self.session_folders = {}
    
    def create_session_structure(self, name, base_path):
        """Create folder structure for a session with timestamp"""
        # Create unique folder with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_folder = os.path.join(base_path, f"{name}_{timestamp}")
        
        # Create main session folder
        os.makedirs(session_folder, exist_ok=True)
        
        # Create pose folders
        poses = ["front", "left", "right", "up", "down"]
        for pose in poses:
            pose_folder = os.path.join(session_folder, pose)
            os.makedirs(pose_folder, exist_ok=True)
        
        return session_folder
    
    def save_images_with_annotations(self, images, detection_results, name, base_path, pose, app_instance=None):
        """Save captured images with face detection annotations"""
        try:
            # Use existing session folder or create new one
            if app_instance and app_instance.current_session_folder:
                session_folder = app_instance.current_session_folder
            else:
                # Create new session structure
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                session_folder = os.path.join(base_path, f"{name}_{timestamp}")
                
                # Create main session folder
                os.makedirs(session_folder, exist_ok=True)
                
                # Create pose folders
                poses = ["front", "left", "right", "up", "down"]
                for p in poses:
                    pose_folder = os.path.join(session_folder, p)
                    os.makedirs(pose_folder, exist_ok=True)
                
                # Store session folder for reuse
                if app_instance:
                    app_instance.current_session_folder = session_folder
            
            pose_folder = os.path.join(session_folder, pose)
            
            # Count existing images in pose folder
            existing_files = [f for f in os.listdir(pose_folder) if f.endswith('.jpg') and not f.endswith('_annotated.jpg')]
            start_index = len(existing_files) + 1
            
            # Get class ID for annotations - use session folder name
            session_folder_name = os.path.basename(session_folder)
            
            # Create global annotations folder in base_path
            global_annotations_dir = os.path.join(base_path, "annotations")
            os.makedirs(global_annotations_dir, exist_ok=True)
            classes_file = os.path.join(global_annotations_dir, "classes.txt")
            class_id = self.get_class_id(session_folder_name, classes_file)
            
            saved_count = 0
            
            for i, (image, detection_result) in enumerate(zip(images, detection_results)):
                if start_index + i > 30:  # Don't save more than 30 per pose
                    break
                
                # File names
                base_filename = f"{pose}_{start_index + i:03d}"
                image_path = os.path.join(pose_folder, f"{base_filename}.jpg")
                annotated_path = os.path.join(pose_folder, f"{base_filename}_annotated.jpg")
                annotation_path = os.path.join(pose_folder, f"{base_filename}.txt")
                
                # Save original image
                cv2.imwrite(image_path, image)
                
                # Save annotated image (with bounding box)
                cv2.imwrite(annotated_path, detection_result['annotated_frame'])
                
                # Save annotation file if face was detected
                if detection_result['detected'] and detection_result['bbox']:
                    bbox = detection_result['bbox']
                    with open(annotation_path, 'w') as f:
                        # YOLO format: class_id x_center y_center width height
                        f.write(f"{class_id} {bbox['x_center']:.6f} {bbox['y_center']:.6f} "
                               f"{bbox['width']:.6f} {bbox['height']:.6f}\n")
                
                saved_count += 1
            
            # Update training list
            self.update_training_list(global_annotations_dir, session_folder, pose, saved_count)
            
            return saved_count
            
        except Exception as e:
            print(f"Error saving images with annotations: {e}")
            return 0
    
    def update_training_list(self, annotations_dir, session_folder, pose, count):
        """Update train.txt with new image paths"""
        train_file = os.path.join(annotations_dir, "train.txt")
        
        try:
            # Get existing entries
            existing_entries = set()
            if os.path.exists(train_file):
                with open(train_file, 'r') as f:
                    existing_entries = set(line.strip() for line in f.readlines())
            
            # Add new entries
            pose_folder = os.path.join(session_folder, pose)
            new_entries = []
            
            for i in range(1, count + 1):
                image_path = os.path.join(pose_folder, f"{pose}_{i:03d}.jpg")
                if os.path.exists(image_path):
                    new_entries.append(image_path)
            
            # Combine and save
            all_entries = existing_entries.union(set(new_entries))
            with open(train_file, 'w') as f:
                for entry in sorted(all_entries):
                    f.write(f"{entry}\n")
                    
        except Exception as e:
            print(f"Error updating training list: {e}")
    
    def get_class_id(self, session_folder_name, classes_file_path):
        """Get or create class ID for session folder"""
        # Read existing classes
        classes = []
        if os.path.exists(classes_file_path):
            with open(classes_file_path, 'r') as f:
                classes = [line.strip() for line in f.readlines() if line.strip()]
        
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
        """Save captured images to appropriate folder"""
        try:
            # Use existing session folder or create new one
            if app_instance and app_instance.current_session_folder:
                session_folder = app_instance.current_session_folder
            else:
                # Create new session structure
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                session_folder = os.path.join(base_path, f"{name}_{timestamp}")
                
                # Create main session folder
                os.makedirs(session_folder, exist_ok=True)
                
                # Create pose folders
                poses = ["front", "left", "right", "up", "down"]
                for p in poses:
                    pose_folder = os.path.join(session_folder, p)
                    os.makedirs(pose_folder, exist_ok=True)
                
                # Store session folder for reuse
                if app_instance:
                    app_instance.current_session_folder = session_folder
            
            pose_folder = os.path.join(session_folder, pose)
            
            # Count existing images in pose folder
            existing_files = [f for f in os.listdir(pose_folder) if f.endswith('.jpg')]
            start_index = len(existing_files) + 1
            
            saved_count = 0
            
            for i, image in enumerate(images):
                if start_index + i > 30:  # Don't save more than 30 per pose
                    break
                
                # Simple filename: pose_001.jpg, pose_002.jpg, etc.
                filename = f"{pose}_{start_index + i:03d}.jpg"
                filepath = os.path.join(pose_folder, filename)
                
                # Save image
                cv2.imwrite(filepath, image)
                saved_count += 1
            
            return saved_count
            
        except Exception as e:
            print(f"Error saving images: {e}")
            return 0
    
    def count_existing_images(self, name, base_path, pose):
        """Count existing images for a specific pose"""
        # This is now mainly for compatibility - in practice, 
        # we'll be working with one session at a time
        return 0
    

    def get_session_info(self, name, base_path):
        """Get information about existing session"""
        poses = ["front", "left", "right", "up", "down"]
        pose_counts = {}
        
        for pose in poses:
            pose_counts[pose] = self.count_existing_images(name, base_path, pose)
        
        return pose_counts
    
    def delete_pose_images(self, name, base_path, pose):
        """Delete all images for a specific pose"""
        # This method is simplified since we work with one session at a time
        return False