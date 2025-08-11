import flet as ft
from components.camera_component import CameraComponent
from components.controls_component import ControlsComponent
from components.pose_manager import PoseManager
from utils.file_manager import FileManager

class PoseCaptureApp:
    def __init__(self):
        self.name = ""
        self.path = "data_set"
        self.current_pose = "front"
        self.poses = ["front", "left", "right", "up", "down"]
        self.pose_counts = {pose: 0 for pose in self.poses}
        self.current_session_folder = None  # Track current session folder
        self.detection_mode = False  # Phone detection mode
        self.pipeline = None  # Student-phone detection pipeline
        
        # Components
        self.camera = None
        self.controls = None
        self.pose_manager = None
        self.file_manager = FileManager()
        
    def main(self, page: ft.Page):
        page.title = "Pose Capture App"
        page.window.width = 1400
        page.window.height = 900
        page.padding = 20
        page.scroll = ft.ScrollMode.AUTO
        page.theme_mode = ft.ThemeMode.DARK
        
        # Store page reference
        self.page = page
        
        # Add keyboard shortcut for fullscreen
        def on_keyboard(e: ft.KeyboardEvent):
            if e.key == "Enter" and e.alt:
                page.window.full_screen = not page.window.full_screen
                page.update()
        
        page.on_keyboard_event = on_keyboard
        
        # Don't prevent close - let it close naturally
        # page.window_prevent_close = True
        
        # Initialize components
        self.camera = CameraComponent(self)
        self.controls = ControlsComponent(self)
        self.pose_manager = PoseManager(self)
        
        # Name input
        self.name_field = ft.TextField(
            label="Subject Name",
            width=350,
            height=60,
            on_change=self.on_name_change,
            border_radius=10
        )
        
        # Path input
        self.path_field = ft.TextField(
            label="Dataset Path",
            value=self.path,
            width=350,
            height=60,
            on_change=self.on_path_change,
            border_radius=10
        )
        
        # Progress bar
        self.progress_bar = ft.ProgressBar(
            width=350,
            visible=False,
            color=ft.colors.BLUE_400,
            bgcolor=ft.colors.GREY_300
        )
        
        # Progress text
        self.progress_text = ft.Text("Ready", size=16, weight=ft.FontWeight.W_500)
        
        # Total progress
        self.total_progress = ft.Text(
            f"Total: {sum(self.pose_counts.values())}/150",
            size=18,
            weight=ft.FontWeight.BOLD,
            color=ft.colors.BLUE_400
        )
        
        # Layout
        page.add(
            ft.Container(
                content=ft.ResponsiveRow([
                    # Left Panel - Controls
                    ft.Container(
                        content=ft.Column([
                            ft.Container(
                                content=ft.Text("Pose Capture Studio", size=24, weight=ft.FontWeight.BOLD),
                                margin=ft.margin.only(bottom=20)
                            ),
                            
                            # Input Section
                            ft.Container(
                                content=ft.Column([
                                    ft.Text("Session Details", size=18, weight=ft.FontWeight.W_600),
                                    self.name_field,
                                    self.path_field,
                                ], spacing=15),
                                padding=20,
                                bgcolor=ft.colors.SURFACE_VARIANT,
                                border_radius=15,
                                margin=ft.margin.only(bottom=20)
                            ),
                            
                            # Camera Controls
                            ft.Container(
                                content=self.controls.build(),
                                padding=20,
                                bgcolor=ft.colors.SURFACE_VARIANT,
                                border_radius=15,
                                margin=ft.margin.only(bottom=20)
                            ),
                            
                            # Progress Section
                            ft.Container(
                                content=ft.Column([
                                    ft.Text("Progress", size=18, weight=ft.FontWeight.W_600),
                                    self.progress_text,
                                    self.progress_bar,
                                    self.total_progress,
                                ], spacing=10),
                                padding=20,
                                bgcolor=ft.colors.SURFACE_VARIANT,
                                border_radius=15,
                            ),
                            
                        ], spacing=0),
                        col={"sm": 12, "md": 5, "lg": 4},
                        padding=20
                    ),
                    
                    # Middle Panel - Camera
                    ft.Container(
                        content=self.camera.build(),
                        col={"sm": 12, "md": 7, "lg": 5},
                        padding=20
                    ),
                    
                    # Right Panel - Pose Manager
                    ft.Container(
                        content=ft.Container(
                            content=self.pose_manager.build(),
                            padding=20,
                            bgcolor=ft.colors.SURFACE_VARIANT,
                            border_radius=15,
                        ),
                        col={"sm": 12, "md": 12, "lg": 3},
                        padding=20
                    ),
                    
                ], spacing=0),
                expand=True
            )
        )
        
        # Start camera automatically is removed - user controls it now
        
    def on_name_change(self, e):
        self.name = e.control.value
        # Don't reset session folder when name changes during a session
        # Only reset pose counts for display
        self.pose_counts = {pose: 0 for pose in self.poses}
        self.update_ui()
        
    def on_path_change(self, e):
        self.path = e.control.value
        
    def update_ui(self):
        """Update UI elements"""
        if hasattr(self, 'total_progress'):
            total_images = sum(self.pose_counts.values())
            self.total_progress.value = f"Total: {total_images}/150"
            self.total_progress.update()
        
        # Update pose manager
        if self.pose_manager:
            self.pose_manager.update_counts()
    
    def show_close_confirmation(self):
        """Show confirmation dialog before closing"""
        def close_app(e):
            # Stop camera if running
            if self.camera and self.camera.camera_active:
                self.camera.stop_camera()
            
            # Close dialog
            dialog.open = False
            self.page.update()
            
            # Close the page/window using new API
            self.page.window.close()
        
        def cancel_close(e):
            dialog.open = False
            self.page.update()
        
        dialog = ft.AlertDialog(
            title=ft.Text("Confirm Exit"),
            content=ft.Text("Are you sure you want to close the application?"),
            actions=[
                ft.TextButton("Cancel", on_click=cancel_close),
                ft.TextButton(
                    "Yes, Close", 
                    on_click=close_app,
                    style=ft.ButtonStyle(color=ft.colors.RED_600)
                )
            ]
        )
        
        # Use new overlay method instead of deprecated dialog
        self.page.overlay.append(dialog)
        dialog.open = True
        self.page.update()
    
    def close_application(self):
        """Handle close button click"""
        self.show_close_confirmation()

if __name__ == "__main__":
    app = PoseCaptureApp()
    ft.app(target=app.main)