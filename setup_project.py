#!/usr/bin/env python3
import os

def setup_project():
    # Create directories
    dirs = [
        "pose_capture_app",
        "pose_capture_app/components", 
        "pose_capture_app/utils"
    ]
    
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        print(f"Created: {d}/")
    
    # Create empty files
    files = [
        "pose_capture_app/main.py",
        "pose_capture_app/components/__init__.py",
        "pose_capture_app/components/camera_component.py",
        "pose_capture_app/components/controls_component.py", 
        "pose_capture_app/components/pose_manager.py",
        "pose_capture_app/utils/__init__.py",
        "pose_capture_app/utils/file_manager.py"
    ]
    
    for f in files:
        open(f, 'w').close()
        print(f"Created: {f}")
    
    print("\nProject structure created successfully!")

if __name__ == "__main__":
    setup_project()