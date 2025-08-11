import flet as ft
import os
import shutil

class PoseManager:
    def __init__(self, app):
        self.app = app
        self.radio_group = None
        self.pose_counts_display = {}
        self.delete_buttons = {}
        
    def build(self):
        """Build pose manager UI component"""
        # Radio buttons for poses
        radio_controls = []
        for pose in self.app.poses:
            radio_controls.append(
                ft.Radio(
                    value=pose,
                    label=f"{pose.capitalize()}",
                )
            )
        
        self.radio_group = ft.RadioGroup(
            content=ft.Column(radio_controls, spacing=8),
            value=self.app.current_pose,
            on_change=self.on_pose_change
        )
        
        # Pose counts and delete buttons
        pose_status_controls = []
        for pose in self.app.poses:
            count_text = ft.Text(f"0/30", size=14, weight=ft.FontWeight.BOLD)
            self.pose_counts_display[pose] = count_text
            
            delete_btn = ft.IconButton(
                icon=ft.icons.DELETE_OUTLINE,
                tooltip=f"Delete {pose} images",
                on_click=lambda e, p=pose: self.delete_pose_images(e, p),
                icon_color=ft.colors.RED_400,
                icon_size=18
            )
            self.delete_buttons[pose] = delete_btn
            
            pose_status_controls.append(
                ft.Container(
                    content=ft.Row([
                        ft.Text(f"{pose.capitalize()}", width=60, size=13),
                        count_text,
                        delete_btn
                    ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                    padding=8,
                    bgcolor=ft.colors.SURFACE,
                    border_radius=8,
                    margin=ft.margin.only(bottom=5)
                )
            )
        
        return ft.Column([
            ft.Text("Pose Selection", size=18, weight=ft.FontWeight.W_600),
            self.radio_group,
            ft.Divider(height=20),
            ft.Text("Status & Controls", size=16, weight=ft.FontWeight.W_500),
            ft.Column(pose_status_controls, spacing=0),
            ft.Divider(height=20),
            ft.ElevatedButton(
                text="Close Application",
                icon=ft.icons.CLOSE,
                on_click=self.close_app,
                width=250,
                height=50,
                style=ft.ButtonStyle(
                    color=ft.colors.WHITE,
                    bgcolor=ft.colors.RED_600,
                    shape=ft.RoundedRectangleBorder(radius=10)
                )
            )
        ], spacing=15)
    
    def on_pose_change(self, e):
        """Handle pose selection change"""
        self.app.current_pose = e.control.value
        self.app.controls.update_button_state()
    
    def update_selection(self):
        """Update radio button selection"""
        if self.radio_group:
            self.radio_group.value = self.app.current_pose
            self.radio_group.update()
            self.app.controls.update_button_state()
    
    def update_counts(self):
        """Update pose count displays"""
        for pose in self.app.poses:
            count = self.app.pose_counts[pose]
            if pose in self.pose_counts_display:
                self.pose_counts_display[pose].value = f"{count}/30"
                
                # Color coding
                if count == 0:
                    self.pose_counts_display[pose].color = ft.colors.GREY_600
                elif count < 30:
                    self.pose_counts_display[pose].color = ft.colors.ORANGE_600
                else:
                    self.pose_counts_display[pose].color = ft.colors.GREEN_600
                
                self.pose_counts_display[pose].update()
        
        # Update controls
        self.app.controls.update_button_state()
    
    def delete_pose_images(self, e, pose):
        """Delete all images for a specific pose"""
        def confirm_delete(e):
            dialog.open = False
            page.update()
            self._perform_delete(pose)
        
        def cancel_delete(e):
            dialog.open = False
            page.update()
        
        # Confirmation dialog
        dialog = ft.AlertDialog(
            title=ft.Text("Confirm Delete"),
            content=ft.Text(f"Delete all {self.app.pose_counts[pose]} images for pose '{pose}'?"),
            actions=[
                ft.TextButton("Cancel", on_click=cancel_delete),
                ft.TextButton(
                    "Delete", 
                    on_click=confirm_delete,
                    style=ft.ButtonStyle(color=ft.colors.RED_600)
                )
            ]
        )
        
        # Show dialog using overlay
        page = e.control.page
        page.overlay.append(dialog)
        dialog.open = True
        page.update()
    
    def _perform_delete(self, pose):
        """Actually delete the pose images"""
        try:
            pose_folder = os.path.join(self.app.path, f"{self.app.name}_session", pose)
            if os.path.exists(pose_folder):
                shutil.rmtree(pose_folder)
                os.makedirs(pose_folder, exist_ok=True)
            
            # Reset count
            self.app.pose_counts[pose] = 0
            self.app.update_ui()
            
            # Show success message
            self.show_message("Success", f"Deleted all images for pose '{pose}'")
            
        except Exception as ex:
            self.show_message("Error", f"Failed to delete images: {str(ex)}")
    
    def show_message(self, title, message):
        """Show information dialog"""
        def close_dialog(e):
            dialog.open = False
            e.control.page.update()
        
        dialog = ft.AlertDialog(
            title=ft.Text(title),
            content=ft.Text(message),
            actions=[
                ft.TextButton("OK", on_click=close_dialog)
            ]
        )
        
        # Show dialog using overlay
        if hasattr(self, 'radio_group') and self.radio_group.page:
            page = self.radio_group.page
            page.overlay.append(dialog)
            dialog.open = True
            page.update()
    
    def close_app(self, e):
        """Handle close button click"""
        self.app.close_application()