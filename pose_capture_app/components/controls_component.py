import flet as ft

class ControlsComponent:
    def __init__(self, app):
        self.app = app
        self.start_camera_button = None
        self.stop_camera_button = None
        self.start_button = None
        self.new_session_button = None
        self.close_button = None
        self.detection_button = None
        self.build_database_button = None
        self.detection_active = False
    
    def start_camera(self, e):
        """Handle start camera button click"""
        self.app.camera.start_camera()
        if self.app.camera.camera_active:
            self.start_camera_button.disabled = True
            self.stop_camera_button.disabled = False
            self.start_button.disabled = False
            self.update_buttons()
    
    def stop_camera(self, e):
        """Handle stop camera button click"""
        self.app.camera.stop_camera()
        self.start_camera_button.disabled = False
        self.stop_camera_button.disabled = True
        self.start_button.disabled = True
        self.update_buttons()
    
    def start_capture(self, e):
        """Handle start capture button click"""
        if not self.app.camera.camera_active:
            self.show_error("Please start camera first")
            return
            
        if not self.app.name.strip():
            self.show_error("Please enter a name")
            return
            
        if not self.app.path.strip():
            self.show_error("Please enter a path")
            return
        
        if self.app.pose_counts[self.app.current_pose] >= 30:
            self.show_error(f"Pose '{self.app.current_pose}' already has 30 images")
            return
        
        if self.app.camera.is_capturing():
            self.show_error("Already capturing images")
            return
        
        remaining = 30 - self.app.pose_counts[self.app.current_pose]
        capture_count = min(30, remaining)
        self.app.camera.capture_images(capture_count)
    
    def new_session(self, e):
        """Start a new session"""
        if self.app.camera.camera_active:
            self.app.camera.stop_camera()
            self.stop_camera_button.disabled = True
            self.start_camera_button.disabled = False
            self.start_button.disabled = True
            self.update_buttons()
        
        self.app.name_field.value = ""
        self.app.name = ""
        self.app.name_field.update()
        
        self.app.pose_counts = {pose: 0 for pose in self.app.poses}
        self.app.current_pose = "front"
        self.app.current_session_folder = None
        
        self.app.update_ui()
        if self.app.pose_manager:
            self.app.pose_manager.update_selection()
        
        self.show_message("New Session", "Ready for new subject capture!")
    
    def toggle_detection(self, e):
        """Toggle phone detection mode"""
        if not self.detection_active:
            if not hasattr(self.app, 'pipeline'):
                from utils.student_phone_pipeline import StudentPhonePipeline
                self.app.pipeline = StudentPhonePipeline()
            
            self.app.detection_mode = True
            self.detection_active = True
            self.detection_button.text = "Stop Phone Detection"
            self.detection_button.style.bgcolor = ft.colors.RED_600
            self.show_message("Detection Started", "Phone usage detection is now active!")
        else:
            self.app.detection_mode = False
            self.detection_active = False
            self.detection_button.text = "Start Phone Detection"
            self.detection_button.style.bgcolor = ft.colors.ORANGE_600
            self.show_message("Detection Stopped", "Phone usage detection stopped.")
        
        self.detection_button.update()
    
    def build_database(self, e):
        """Build face recognition database from captured sessions"""
        try:
            # Import here to avoid circular imports
            from utils.student_phone_pipeline import StudentPhonePipeline
            
            # Create pipeline if not exists
            if not hasattr(self.app, 'pipeline') or self.app.pipeline is None:
                self.app.pipeline = StudentPhonePipeline()
            
            # Build database from data_set folder
            success = self.app.pipeline.build_face_database_from_sessions(self.app.path)
            
            if success:
                stats, total_faces = self.app.pipeline.face_recognizer.get_database_stats()
                message = f"Database built successfully!\n{len(stats)} people with {total_faces} face embeddings."
                self.show_message("Database Built", message)
            else:
                self.show_message("Build Failed", "No valid sessions found to build database.")
                
        except Exception as ex:
            print(f"Database build error: {ex}")
            self.show_message("Error", f"Failed to build database: {str(ex)}")
    
    def close_app(self, e):
        """Handle close button click"""
        self.app.close_application()

    def build(self):
        """Build controls UI component"""
        self.start_camera_button = ft.ElevatedButton(
            text="Start Camera",
            icon=ft.icons.VIDEOCAM,
            on_click=self.start_camera,
            width=160,
            height=50,
            style=ft.ButtonStyle(
                color=ft.colors.WHITE,
                bgcolor=ft.colors.GREEN_600,
                shape=ft.RoundedRectangleBorder(radius=10)
            )
        )
        
        self.stop_camera_button = ft.ElevatedButton(
            text="Stop Camera",
            icon=ft.icons.VIDEOCAM_OFF,
            on_click=self.stop_camera,
            width=160,
            height=50,
            style=ft.ButtonStyle(
                color=ft.colors.WHITE,
                bgcolor=ft.colors.RED_600,
                shape=ft.RoundedRectangleBorder(radius=10)
            ),
            disabled=True
        )
        
        self.start_button = ft.ElevatedButton(
            text="Capture Images",
            icon=ft.icons.CAMERA_ALT,
            on_click=self.start_capture,
            width=340,
            height=55,
            style=ft.ButtonStyle(
                color=ft.colors.WHITE,
                bgcolor=ft.colors.BLUE_600,
                shape=ft.RoundedRectangleBorder(radius=10)
            ),
            disabled=True
        )
        
        self.new_session_button = ft.ElevatedButton(
            text="New Session",
            icon=ft.icons.REFRESH,
            on_click=self.new_session,
            width=340,
            height=50,
            style=ft.ButtonStyle(
                color=ft.colors.WHITE,
                bgcolor=ft.colors.PURPLE_600,
                shape=ft.RoundedRectangleBorder(radius=10)
            )
        )
        
        self.close_button = ft.ElevatedButton(
            text="Close Application",
            icon=ft.icons.CLOSE,
            on_click=self.close_app,
            width=340,
            height=50,
            style=ft.ButtonStyle(
                color=ft.colors.WHITE,
                bgcolor=ft.colors.RED_600,
                shape=ft.RoundedRectangleBorder(radius=10)
            )
        )
        
        self.detection_button = ft.ElevatedButton(
            text="Start Phone Detection",
            icon=ft.icons.SECURITY,
            on_click=self.toggle_detection,
            width=340,
            height=50,
            style=ft.ButtonStyle(
                color=ft.colors.WHITE,
                bgcolor=ft.colors.ORANGE_600,
                shape=ft.RoundedRectangleBorder(radius=10)
            )
        )
        
        self.build_database_button = ft.ElevatedButton(
            text="Build Face Database",
            icon=ft.icons.STORAGE,
            on_click=self.build_database,
            width=340,
            height=50,
            style=ft.ButtonStyle(
                color=ft.colors.WHITE,
                bgcolor=ft.colors.PURPLE_600,
                shape=ft.RoundedRectangleBorder(radius=10)
            )
        )
        
        return ft.Column([
            ft.Text("Camera Controls", size=18, weight=ft.FontWeight.W_600),
            ft.Row([
                self.start_camera_button,
                self.stop_camera_button
            ], spacing=15),
            self.start_button,
            ft.Divider(),
            self.new_session_button,
            ft.Divider(),
            self.build_database_button,
            self.detection_button,
            ft.Divider(),
            self.close_button,
            ft.Container(
                content=ft.Text(
                    "Tip: Press Alt+Enter for fullscreen",
                    size=11,
                    color=ft.colors.GREY_600,
                    italic=True
                ),
                padding=ft.padding.only(top=5)
            )
        ], spacing=15)
    
    def show_error(self, message):
        """Show error dialog"""
        def close_dialog(e):
            dialog.open = False
            if hasattr(self.app, 'name_field') and hasattr(self.app.name_field, 'page') and self.app.name_field.page:
                self.app.name_field.page.update()
        
        dialog = ft.AlertDialog(
            title=ft.Text("Error"),
            content=ft.Text(message),
            actions=[
                ft.TextButton("OK", on_click=close_dialog)
            ]
        )
        
        if hasattr(self.app, 'name_field') and hasattr(self.app.name_field, 'page') and self.app.name_field.page:
            page = self.app.name_field.page
            page.overlay.append(dialog)
            dialog.open = True
            page.update()
    
    def show_message(self, title, message):
        """Show info message"""
        def close_dialog(e):
            dialog.open = False
            if hasattr(self.app, 'name_field') and hasattr(self.app.name_field, 'page') and self.app.name_field.page:
                self.app.name_field.page.update()
        
        dialog = ft.AlertDialog(
            title=ft.Text(title),
            content=ft.Text(message),
            actions=[
                ft.TextButton("OK", on_click=close_dialog)
            ]
        )
        
        if hasattr(self.app, 'name_field') and hasattr(self.app.name_field, 'page') and self.app.name_field.page:
            page = self.app.name_field.page
            page.overlay.append(dialog)
            dialog.open = True
            page.update()

    def update_buttons(self):
        """Update button states"""
        if hasattr(self, 'start_camera_button'):
            self.start_camera_button.update()
        if hasattr(self, 'stop_camera_button'):
            self.stop_camera_button.update()
        if hasattr(self, 'start_button'):
            self.start_button.update()

    def update_button_state(self):
        """Update button state based on current conditions"""
        if self.start_button:
            current_count = self.app.pose_counts[self.app.current_pose]
            if current_count >= 30:
                self.start_button.text = f"Pose '{self.app.current_pose}' Complete (30/30)"
                self.start_button.disabled = True
            else:
                remaining = 30 - current_count
                self.start_button.text = f"Capture {remaining} images ({self.app.current_pose})"
                self.start_button.disabled = False
            
            self.start_button.update()