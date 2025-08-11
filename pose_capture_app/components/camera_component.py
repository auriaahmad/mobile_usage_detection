import flet as ft
import cv2
import threading
import time
import base64
from io import BytesIO
from PIL import Image
from utils.face_detector import FaceDetector

class CameraComponent:
    def __init__(self, app):
        self.app = app
        self.camera = None
        self.camera_active = False
        self.capturing = False
        self.image_display = None
        self.countdown_overlay = None
        self.camera_container = None
        self.placeholder_text = None
        self.face_detector = FaceDetector()
        self.current_capture_progress = 0
        self.current_face_count = 0
        
    def build(self):
        """Build camera UI component"""
        self.image_display = ft.Image(
            src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==",
            width=700,
            height=500,
            fit=ft.ImageFit.CONTAIN,
            border_radius=15,
            visible=False  # Start hidden
        )
        
        # Placeholder text when camera is off
        self.placeholder_text = ft.Container(
            content=ft.Column([
                ft.Icon(ft.icons.VIDEOCAM_OFF, size=80, color=ft.colors.GREY_600),
                ft.Text(
                    "Please start camera to capture",
                    size=20,
                    weight=ft.FontWeight.BOLD,
                    color=ft.colors.GREY_600,
                    text_align=ft.TextAlign.CENTER
                )
            ], alignment=ft.MainAxisAlignment.CENTER, horizontal_alignment=ft.CrossAxisAlignment.CENTER),
            width=700,
            height=500,
            bgcolor=ft.colors.GREY_200,
            border_radius=15,
            alignment=ft.alignment.center
        )
        
        # Countdown overlay
        self.countdown_overlay = ft.Container(
            content=ft.Text(
                "3",
                size=120,
                weight=ft.FontWeight.BOLD,
                color=ft.colors.WHITE,
                text_align=ft.TextAlign.CENTER
            ),
            width=700,
            height=500,
            bgcolor=ft.colors.with_opacity(0.7, ft.colors.BLACK),
            border_radius=15,
            alignment=ft.alignment.center,
            visible=False
        )
        
        # Stack camera, placeholder, and overlay
        self.camera_container = ft.Stack([
            self.image_display,
            self.placeholder_text,
            self.countdown_overlay
        ])
        
        return ft.Container(
            content=ft.Column([
                ft.Text("Camera Feed", size=20, weight=ft.FontWeight.BOLD),
                ft.Container(
                    content=self.camera_container,
                    bgcolor=ft.colors.BLACK12,
                    border_radius=15,
                    padding=10,
                    border=ft.border.all(2, ft.colors.OUTLINE_VARIANT)
                ),
            ], spacing=15, horizontal_alignment=ft.CrossAxisAlignment.CENTER),
            expand=True
        )
    
    def start_camera(self):
        """Start camera feed"""
        # Stop existing camera first
        if self.camera_active:
            self.stop_camera()
        
        try:
            # Try different camera indices
            for camera_index in [0, 1, 2]:
                self.camera = cv2.VideoCapture(camera_index)
                if self.camera.isOpened():
                    # Test if we can read a frame
                    ret, frame = self.camera.read()
                    if ret:
                        self.camera_active = True
                        # Hide placeholder and show camera
                        if self.placeholder_text:
                            self.placeholder_text.visible = False
                            self.placeholder_text.update()
                        if self.image_display:
                            self.image_display.visible = True
                            self.image_display.update()
                        threading.Thread(target=self._camera_thread, daemon=True).start()
                        return True
                    else:
                        self.camera.release()
            
            # If we get here, no camera worked
            self.show_camera_error("No working camera found")
            return False
            
        except Exception as e:
            self.show_camera_error(f"Failed to initialize camera: {str(e)}")
            return False
    
    def show_camera_error(self, message):
        """Show camera error dialog"""
        def close_dialog(e):
            dialog.open = False
            if hasattr(e.control, 'page'):
                e.control.page.update()
        
        dialog = ft.AlertDialog(
            title=ft.Text("Camera Error"),
            content=ft.Text(message),
            actions=[
                ft.TextButton("OK", on_click=close_dialog)
            ]
        )
        
        if self.image_display and hasattr(self.image_display, 'page') and self.image_display.page:
            page = self.image_display.page
            page.overlay.append(dialog)
            dialog.open = True
            page.update()
    
    def stop_camera(self):
        """Stop camera feed"""
        self.camera_active = False
        if self.camera:
            self.camera.release()
        
        # Clear the camera display and show placeholder
        if self.image_display:
            self.image_display.src_base64 = None
            self.image_display.src = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
            self.image_display.update()
        
        # Show placeholder when camera is stopped
        if self.placeholder_text:
            self.placeholder_text.visible = True
            self.placeholder_text.update()
    
    def _camera_thread(self):
        """Camera feed thread with real-time face detection"""
        while self.camera_active:
            if self.camera and self.camera.isOpened():
                ret, frame = self.camera.read()
                if ret:
                    # Mirror the frame horizontally for selfie view
                    frame = cv2.flip(frame, 1)
                    
                    # Choose detection mode
                    if (hasattr(self.app, 'detection_mode') and self.app.detection_mode and 
                        hasattr(self.app, 'pipeline') and self.app.pipeline is not None):
                        # Phone usage detection mode
                        try:
                            detection_results = self.app.pipeline.detect_student_phone_usage(frame)
                            frame = detection_results['frame_annotated']
                        except Exception as e:
                            print(f"Detection error: {e}")
                            # Fallback to normal face detection
                            _, _, frame = self.face_detector.detect_face(frame)
                            self.add_pose_overlay(frame)
                    else:
                        # Normal face detection mode
                        _, _, frame = self.face_detector.detect_face(frame)
                        # Add current pose overlay
                        self.add_pose_overlay(frame)
                    
                    # Convert frame to base64
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil_image = Image.fromarray(frame_rgb)
                    buffer = BytesIO()
                    pil_image.save(buffer, format='JPEG')
                    buffer.seek(0)
                    
                    # Update display
                    if self.image_display:
                        self.image_display.src_base64 = base64.b64encode(buffer.getvalue()).decode()
                        try:
                            self.image_display.update()
                        except:
                            pass
            
            time.sleep(0.033)  # ~30 FPS
    
    def add_pose_overlay(self, frame):
        """Add current pose and status overlay to frame"""
        h, w = frame.shape[:2]
        
        # Current pose overlay (top-right)
        pose_text = f"Pose: {self.app.current_pose.upper()}"
        
        # Show real-time progress during capture or static count
        if self.capturing:
            count_text = f"{self.current_capture_progress}/30"
            face_text = f"Faces: {self.current_face_count}"
        else:
            count_text = f"{self.app.pose_counts[self.app.current_pose]}/30"
            face_text = "Ready"
        
        # Background rectangle for text
        cv2.rectangle(frame, (w-220, 10), (w-10, 100), (0, 0, 0), -1)
        cv2.rectangle(frame, (w-220, 10), (w-10, 100), (255, 255, 255), 2)
        
        # Pose text
        cv2.putText(frame, pose_text, (w-210, 35), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Count text
        cv2.putText(frame, count_text, (w-210, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Face count text
        cv2.putText(frame, face_text, (w-210, 85), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Status overlay (top-left)
        if self.capturing:
            status_text = "CAPTURING..."
            cv2.rectangle(frame, (10, 10), (180, 50), (0, 0, 255), -1)
            cv2.putText(frame, status_text, (20, 35), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        elif self.app.pose_counts[self.app.current_pose] >= 30:
            status_text = "COMPLETE!"
            cv2.rectangle(frame, (10, 10), (140, 50), (0, 255, 0), -1)
            cv2.putText(frame, status_text, (20, 35), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    def capture_images(self, count=30):
        """Capture multiple images with countdown"""
        if self.capturing or not self.camera_active:
            return
        
        threading.Thread(target=self._capture_thread, args=(count,), daemon=True).start()
    
    def _capture_thread(self, count):
        """Capture images in separate thread with face detection"""
        self.capturing = True
        self.current_capture_progress = 0
        self.current_face_count = 0
        
        # Countdown with overlay
        for i in range(3, 0, -1):
            if self.countdown_overlay:
                self.countdown_overlay.content.value = str(i)
                self.countdown_overlay.visible = True
                self.countdown_overlay.update()
            
            self.app.progress_text.value = f"Get ready... {i}"
            self.app.progress_text.update()
            time.sleep(1)
        
        # Hide countdown
        if self.countdown_overlay:
            self.countdown_overlay.visible = False
            self.countdown_overlay.update()
        
        # Show progress bar
        self.app.progress_bar.visible = True
        self.app.progress_bar.value = 0
        self.app.progress_bar.update()
        
        captured_images = []
        face_detection_results = []
        successful_detections = 0
        
        for i in range(count):
            if not self.camera_active:
                break
                
            ret, frame = self.camera.read()
            if ret:
                # Mirror the frame for saving (same as display)
                frame = cv2.flip(frame, 1)
                
                # Detect face in the frame
                face_detected, bbox, annotated_frame = self.face_detector.detect_face(frame)
                
                if face_detected:
                    successful_detections += 1
                
                # Update real-time counters for overlay
                self.current_capture_progress = i + 1
                self.current_face_count = successful_detections
                
                # Store results
                captured_images.append(frame.copy())
                face_detection_results.append({
                    'bbox': bbox,
                    'detected': face_detected,
                    'annotated_frame': annotated_frame
                })
                
                # Update progress with face detection info
                progress = (i + 1) / count
                self.app.progress_bar.value = progress
                detection_status = "✓" if face_detected else "✗"
                self.app.progress_text.value = f"Capturing: {i+1}/{count} {detection_status} ({successful_detections} faces detected)"
                self.app.progress_bar.update()
                self.app.progress_text.update()
                
                time.sleep(0.2)  # Slightly longer delay for processing
        
        # Save images with annotations
        if captured_images:
            saved_count = self.app.file_manager.save_images_with_annotations(
                captured_images, 
                face_detection_results,
                self.app.name, 
                self.app.path, 
                self.app.current_pose,
                self.app  # Pass app instance to track session folder
            )
            
            self.app.pose_counts[self.app.current_pose] += saved_count
            
            # Show detection summary
            detection_rate = (successful_detections / count) * 100 if count > 0 else 0
            self.app.progress_text.value = f"Completed: {successful_detections}/{count} faces detected ({detection_rate:.1f}%)"
            self.app.progress_text.update()
            
            # Auto-switch to next pose if current is complete
            if self.app.pose_counts[self.app.current_pose] >= 30:
                self._switch_to_next_pose()
        
        # Reset capture state
        self.capturing = False
        self.current_capture_progress = 0
        self.current_face_count = 0
        
        # Hide progress bar after short delay
        time.sleep(2)
        self.app.progress_bar.visible = False
        self.app.progress_text.value = "Ready"
        self.app.progress_bar.update()
        self.app.progress_text.update()
        
        # Update UI
        self.app.update_ui()
    
    def _switch_to_next_pose(self):
        """Switch to next incomplete pose"""
        current_index = self.app.poses.index(self.app.current_pose)
        
        for i in range(1, len(self.app.poses)):
            next_index = (current_index + i) % len(self.app.poses)
            next_pose = self.app.poses[next_index]
            
            if self.app.pose_counts[next_pose] < 30:
                self.app.current_pose = next_pose
                self.app.pose_manager.update_selection()
                break
    
    def is_capturing(self):
        """Check if currently capturing"""
        return self.capturing