import cv2
import numpy as np
from datetime import datetime
from utils.face_detector import FaceDetector
from utils.face_recognition_system import FaceRecognitionSystem
from utils.phone_detector import PhoneDetector

class StudentPhonePipeline:
    def __init__(self):
        # Initialize all components
        self.face_detector = FaceDetector()
        self.face_recognizer = FaceRecognitionSystem()
        self.phone_detector = PhoneDetector()
        
        # Detection parameters
        self.proximity_threshold = 150  # pixels - distance threshold for phone usage
        self.violation_history = []  # Store violations for logging
        
        print("Student-Phone Detection Pipeline initialized")
    
    def detect_student_phone_usage(self, frame):
        """
        Main detection pipeline
        Returns: Detection results with violations
        """
        results = {
            'students': [],
            'phones': [],
            'violations': [],
            'frame_annotated': frame.copy()
        }
        
        try:
            # Step 1: Detect faces
            face_detections = []
            ret, frame_copy = True, frame.copy()
            
            # Use existing face detector (returns success, bbox, annotated_frame)
            success, bbox, annotated_frame = self.face_detector.detect_face(frame_copy)
            if success and bbox:
                face_detections.append({
                    'detected': True,
                    'bbox': bbox,
                    'annotated_frame': annotated_frame
                })
            
            # Step 2: Recognize faces from detections
            if face_detections:
                recognized_faces = self.face_recognizer.recognize_faces_from_detections(frame, face_detections)
                results['students'] = recognized_faces
            
            # Step 3: Detect phones
            phone_detections = self.phone_detector.detect_phones(frame)
            results['phones'] = phone_detections
            
            # Step 4: Find violations (student + phone proximity)
            violations = self.find_phone_usage_violations(results['students'], results['phones'])
            results['violations'] = violations
            
            # Step 5: Annotate frame
            results['frame_annotated'] = self.draw_all_detections(frame, results)
            
            # Step 6: Log violations
            if violations:
                self.log_violations(violations)
            
        except Exception as e:
            print(f"Pipeline error: {e}")
        
        return results
    
    def find_phone_usage_violations(self, students, phones):
        """Find students who are using phones based on proximity"""
        violations = []
        
        for student in students:
            if student['identity'] == 'Unknown':
                continue  # Skip unknown faces
            
            student_center = student['center']
            
            for phone in phones:
                phone_center = phone['center']
                distance = self.calculate_distance(student_center, phone_center)
                
                # Check if student and phone are close enough
                if distance < self.proximity_threshold:
                    violation = {
                        'student_name': student['identity'],
                        'student_confidence': student['confidence'],
                        'student_bbox': student['bbox'],
                        'phone_bbox': phone['bbox'],
                        'phone_confidence': phone['confidence'],
                        'distance': distance,
                        'timestamp': datetime.now().isoformat(),
                        'severity': self.get_violation_severity(distance)
                    }
                    violations.append(violation)
                    break  # One phone per student max
        
        return violations
    
    def calculate_distance(self, point1, point2):
        """Calculate Euclidean distance between two points"""
        return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
    
    def get_violation_severity(self, distance):
        """Determine violation severity based on distance"""
        if distance < 50:
            return "HIGH"
        elif distance < 100:
            return "MEDIUM"
        else:
            return "LOW"
    
    def draw_all_detections(self, frame, results):
        """Draw all detections and violations on frame"""
        annotated_frame = frame.copy()
        
        # Draw student faces (blue boxes)
        for student in results['students']:
            x1, y1, x2, y2 = student['bbox']
            identity = student['identity']
            confidence = student['confidence']
            
            # Different colors for known vs unknown
            if identity != 'Unknown':
                color = (255, 0, 0)  # Blue for known students
                label = f"{identity}: {confidence:.2f}"
            else:
                color = (128, 128, 128)  # Gray for unknown
                label = f"Unknown: {confidence:.2f}"
            
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated_frame, label, (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Draw phones (red boxes)
        for phone in results['phones']:
            x1, y1, x2, y2 = phone['bbox']
            confidence = phone['confidence']
            
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(annotated_frame, f"Phone: {confidence:.2f}", (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Draw violations (green highlighting + connection lines)
        for violation in results['violations']:
            student_bbox = violation['student_bbox']
            phone_bbox = violation['phone_bbox']
            student_name = violation['student_name']
            severity = violation['severity']
            
            # Get centers
            student_center = ((student_bbox[0] + student_bbox[2]) // 2, 
                            (student_bbox[1] + student_bbox[3]) // 2)
            phone_center = ((phone_bbox[0] + phone_bbox[2]) // 2, 
                          (phone_bbox[1] + phone_bbox[3]) // 2)
            
            # Draw connection line
            cv2.line(annotated_frame, student_center, phone_center, (0, 255, 0), 3)
            
            # Highlight student with thick green border
            x1, y1, x2, y2 = student_bbox
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 4)
            
            # Add violation text
            violation_text = f"{student_name} USING PHONE ({severity})"
            text_size = cv2.getTextSize(violation_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            
            # Background for text
            cv2.rectangle(annotated_frame, (x1, y1-35), (x1 + text_size[0] + 10, y1-5), 
                         (0, 255, 0), -1)
            cv2.putText(annotated_frame, violation_text, (x1+5, y1-15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        
        # Add summary overlay (top-left corner)
        self.add_summary_overlay(annotated_frame, results)
        
        return annotated_frame
    
    def add_summary_overlay(self, frame, results):
        """Add detection summary to frame"""
        h, w = frame.shape[:2]
        
        # Summary stats
        student_count = len([s for s in results['students'] if s['identity'] != 'Unknown'])
        phone_count = len(results['phones'])
        violation_count = len(results['violations'])
        
        # Background for summary
        cv2.rectangle(frame, (10, 10), (300, 120), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (300, 120), (255, 255, 255), 2)
        
        # Summary text
        cv2.putText(frame, "DETECTION SUMMARY", (20, 35), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"Students: {student_count}", (20, 55), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"Phones: {phone_count}", (20, 75), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"Violations: {violation_count}", (20, 95), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0) if violation_count > 0 else (255, 255, 255), 2)
        
        # Violation details
        if results['violations']:
            violation_names = [v['student_name'] for v in results['violations']]
            violation_text = ', '.join(violation_names[:3])  # Show max 3 names
            if len(violation_names) > 3:
                violation_text += f" +{len(violation_names)-3} more"
            
            cv2.putText(frame, f"Using phones: {violation_text}", (20, 115), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    
    def log_violations(self, violations):
        """Log violations to history and file"""
        timestamp = datetime.now()
        
        for violation in violations:
            # Add to history
            violation['logged_at'] = timestamp.isoformat()
            self.violation_history.append(violation)
            
            # Log to console
            print(f"VIOLATION: {violation['student_name']} using phone "
                  f"(confidence: {violation['student_confidence']:.2f}, "
                  f"distance: {violation['distance']:.1f}px, "
                  f"severity: {violation['severity']})")
        
        # Keep only last 100 violations in memory
        if len(self.violation_history) > 100:
            self.violation_history = self.violation_history[-100:]
    
    def build_face_database_from_sessions(self, data_set_path):
        """Build face recognition database from captured sessions"""
        import os
        
        if not os.path.exists(data_set_path):
            print(f"Dataset path {data_set_path} does not exist")
            return False
        
        session_folders = [f for f in os.listdir(data_set_path) 
                          if os.path.isdir(os.path.join(data_set_path, f)) 
                          and f != 'annotations']
        
        if not session_folders:
            print("No session folders found")
            return False
        
        print(f"Processing {len(session_folders)} sessions...")
        
        success_count = 0
        for session_folder in session_folders:
            session_path = os.path.join(data_set_path, session_folder)
            
            try:
                success = self.face_recognizer.process_captured_session(session_path)
                if success:
                    success_count += 1
                    print(f"✓ Processed: {session_folder}")
                else:
                    print(f"✗ Failed: {session_folder}")
            except Exception as e:
                print(f"✗ Error processing {session_folder}: {e}")
        
        print(f"Successfully processed {success_count}/{len(session_folders)} sessions")
        
        # Show database stats
        stats, total_faces = self.face_recognizer.get_database_stats()
        print(f"Face database now contains {len(stats)} people with {total_faces} total face embeddings")
        
        return success_count > 0
        """Build face recognition database from captured sessions"""
        import os
        
        if not os.path.exists(data_set_path):
            print(f"Dataset path {data_set_path} does not exist")
            return False
        
        session_folders = [f for f in os.listdir(data_set_path) 
                          if os.path.isdir(os.path.join(data_set_path, f)) 
                          and f != 'annotations']
        
        if not session_folders:
            print("No session folders found")
            return False
        
        print(f"Processing {len(session_folders)} sessions...")
        
        success_count = 0
        for session_folder in session_folders:
            session_path = os.path.join(data_set_path, session_folder)
            
            try:
                success = self.face_recognizer.process_captured_session(session_path)
                if success:
                    success_count += 1
                    print(f"✓ Processed: {session_folder}")
                else:
                    print(f"✗ Failed: {session_folder}")
            except Exception as e:
                print(f"✗ Error processing {session_folder}: {e}")
        
        print(f"Successfully processed {success_count}/{len(session_folders)} sessions")
        
        # Show database stats
        stats, total_faces = self.face_recognizer.get_database_stats()
        print(f"Face database now contains {len(stats)} people with {total_faces} total face embeddings")
        
        return success_count > 0
    
    def get_violation_summary(self):
        """Get summary of recent violations"""
        if not self.violation_history:
            return "No violations recorded"
        
        # Count violations per student
        student_counts = {}
        for violation in self.violation_history[-50:]:  # Last 50 violations
            name = violation['student_name']
            student_counts[name] = student_counts.get(name, 0) + 1
        
        # Sort by violation count
        sorted_violations = sorted(student_counts.items(), key=lambda x: x[1], reverse=True)
        
        summary = f"Recent violations (last {len(self.violation_history[-50:])} records):\n"
        for name, count in sorted_violations[:5]:  # Top 5
            summary += f"  {name}: {count} violations\n"
        
        return summary
    
    def reset_violation_history(self):
        """Clear violation history"""
        self.violation_history = []
        print("Violation history cleared")
    
    def save_violation_report(self, filename=None):
        """Save violation report to file"""
        if filename is None:
            filename = f"violation_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        
        try:
            with open(filename, 'w') as f:
                f.write("STUDENT PHONE USAGE VIOLATION REPORT\n")
                f.write("=" * 50 + "\n")
                f.write(f"Generated: {datetime.now().isoformat()}\n")
                f.write(f"Total violations: {len(self.violation_history)}\n\n")
                
                # Summary by student
                student_counts = {}
                for violation in self.violation_history:
                    name = violation['student_name']
                    student_counts[name] = student_counts.get(name, 0) + 1
                
                f.write("VIOLATIONS BY STUDENT:\n")
                f.write("-" * 30 + "\n")
                for name, count in sorted(student_counts.items(), key=lambda x: x[1], reverse=True):
                    f.write(f"{name}: {count} violations\n")
                
                f.write(f"\nDETAILED VIOLATION LOG:\n")
                f.write("-" * 30 + "\n")
                for violation in self.violation_history:
                    f.write(f"{violation['timestamp']}: {violation['student_name']} "
                           f"(confidence: {violation['student_confidence']:.2f}, "
                           f"distance: {violation['distance']:.1f}px, "
                           f"severity: {violation['severity']})\n")
            
            print(f"Violation report saved to {filename}")
            return True
            
        except Exception as e:
            print(f"Error saving report: {e}")
            return False