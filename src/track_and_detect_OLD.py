
#track_and_detect_OLD.py
import cv2
from ultralytics import YOLO
import supervision as sv
import pandas as pd
import os
from collections import defaultdict

class RoboticTracker:
    def __init__(self, model_path):
        # Load your custom trained model
        self.model = YOLO(model_path)
        self.tracker = sv.ByteTrack()
        self.box_annotator = sv.BoxAnnotator()
        self.label_annotator = sv.LabelAnnotator()
        
        # Dictionary to maintain consistent object-to-column mapping
        self.object_column_mapping = {}
        self.next_object_slot = 1
        
    def get_object_column(self, class_name):
        """
        Get or assign a consistent column number for an object class.
        Once a class is assigned to a column, it stays there.
        """
        if class_name not in self.object_column_mapping:
            if self.next_object_slot <= 10:
                self.object_column_mapping[class_name] = self.next_object_slot
                self.next_object_slot += 1
            else:
                # If we've exceeded 10 object slots, don't assign new ones
                return None
        return self.object_column_mapping.get(class_name)
        
    def process_video(self, video_path, output_path=None):
        cap = cv2.VideoCapture(video_path)
        
        # Get video properties for timestamp calculation
        original_fps = int(cap.get(cv2.CAP_PROP_FPS))
        target_fps = 10  # 10 FPS = 0.1s frame gap
        frame_skip = max(1, original_fps // target_fps)
        
        print(f"Original FPS: {original_fps}, Target FPS: {target_fps}, Frame skip: {frame_skip}")
        
        if output_path:
            # Get video properties from input
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            # Create output directory if it doesn't exist
            os.makedirs(output_path, exist_ok=True)
            
            # Define video output path
            video_output_path = os.path.join(output_path, 'tracking_output.mp4')
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(video_output_path, fourcc, target_fps, (width, height))
        
        # Store per-frame data
        frame_data_list = []
        
        frame_id = 0
        processed_frame_id = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Skip frames to achieve 10 FPS
            if frame_id % frame_skip != 0:
                frame_id += 1
                continue
                
            # Calculate timestamp at 10 FPS (0.1s intervals)
            timestamp = processed_frame_id * 0.1  # 10 FPS = 0.1s per frame
            
            # Run detection with your custom model
            results = self.model(frame)[0]
            detections = sv.Detections.from_ultralytics(results)
            
            # Update tracker with new detections
            detections = self.tracker.update_with_detections(detections)
            
            # Organize objects by type for this frame
            frame_objects = defaultdict(list)
            
            for i, detection in enumerate(detections):
                bbox = detection[0].tolist()  # [x1, y1, x2, y2]
                class_id = int(detection[3])
                tracker_id = detection[4] if detection[4] is not None else -1
                class_name = self.model.names[class_id]
                
                # Calculate centroid
                center_x = (bbox[0] + bbox[2]) / 2
                center_y = (bbox[1] + bbox[3]) / 2
                
                # Store object data by class name with bounding box coordinates
                frame_objects[class_name].append({
                    'tracker_id': tracker_id,
                    'center_x': center_x,
                    'center_y': center_y,
                    'bbox': bbox  # Store full bounding box [x1, y1, x2, y2]
                })
            
            # Create frame data row
            frame_data = {}
        
            # Add frame info first - use processed_frame_id for 10 FPS sequence
            frame_data['frame_no'] = processed_frame_id
            frame_data['timestamp'] = round(timestamp, 3)
            
            # Add hand coordinates (prioritize Right_Robotic_Arm, then Left_Robotic_Arm)
            if 'Right_Robotic_Arm' in frame_objects and frame_objects['Right_Robotic_Arm']:
                right_hand = frame_objects['Right_Robotic_Arm'][0]  # Take first detection
                frame_data['right_hand_track_id'] = right_hand['tracker_id']
                frame_data['right_hand_x_center'] = round(right_hand['center_x'], 2)
                frame_data['right_hand_y_center'] = round(right_hand['center_y'], 2)
            else:
                frame_data['right_hand_track_id'] = -1
                frame_data['right_hand_x_center'] = 'NA'
                frame_data['right_hand_y_center'] = 'NA'
                
            if 'Left_Robotic_Arm' in frame_objects and frame_objects['Left_Robotic_Arm']:
                left_hand = frame_objects['Left_Robotic_Arm'][0]  # Take first detection
                frame_data['left_hand_track_id'] = left_hand['tracker_id']
                frame_data['left_hand_x_center'] = round(left_hand['center_x'], 2)
                frame_data['left_hand_y_center'] = round(left_hand['center_y'], 2)
            else:
                frame_data['left_hand_track_id'] = -1
                frame_data['left_hand_x_center'] = 'NA'
                frame_data['left_hand_y_center'] = 'NA'
            
            # Add separate columns for LRA-left, LRA-right, RRA-left, RRA-right WITH BOUNDING BOX COORDINATES
            if 'LRA-left' in frame_objects and frame_objects['LRA-left']:
                lra_left = frame_objects['LRA-left'][0]
                frame_data['left_left_x_centroid'] = round(lra_left['center_x'], 2)
                frame_data['left_left_y_centroid'] = round(lra_left['center_y'], 2)
                frame_data['left_left_x1'] = round(lra_left['bbox'][0], 2)
                frame_data['left_left_y1'] = round(lra_left['bbox'][1], 2)
                frame_data['left_left_x2'] = round(lra_left['bbox'][2], 2)
                frame_data['left_left_y2'] = round(lra_left['bbox'][3], 2)
            else:
                frame_data['left_left_x_centroid'] = 'NA'
                frame_data['left_left_y_centroid'] = 'NA'
                frame_data['left_left_x1'] = 'NA'
                frame_data['left_left_y1'] = 'NA'
                frame_data['left_left_x2'] = 'NA'
                frame_data['left_left_y2'] = 'NA'
            
            if 'LRA-right' in frame_objects and frame_objects['LRA-right']:
                lra_right = frame_objects['LRA-right'][0]
                frame_data['left_right_x_centroid'] = round(lra_right['center_x'], 2)
                frame_data['left_right_y_centroid'] = round(lra_right['center_y'], 2)
                frame_data['left_right_x1'] = round(lra_right['bbox'][0], 2)
                frame_data['left_right_y1'] = round(lra_right['bbox'][1], 2)
                frame_data['left_right_x2'] = round(lra_right['bbox'][2], 2)
                frame_data['left_right_y2'] = round(lra_right['bbox'][3], 2)
            else:
                frame_data['left_right_x_centroid'] = 'NA'
                frame_data['left_right_y_centroid'] = 'NA'
                frame_data['left_right_x1'] = 'NA'
                frame_data['left_right_y1'] = 'NA'
                frame_data['left_right_x2'] = 'NA'
                frame_data['left_right_y2'] = 'NA'
            
            if 'RRA-left' in frame_objects and frame_objects['RRA-left']:
                rra_left = frame_objects['RRA-left'][0]
                frame_data['right_left_x_centroid'] = round(rra_left['center_x'], 2)
                frame_data['right_left_y_centroid'] = round(rra_left['center_y'], 2)
                frame_data['right_left_x1'] = round(rra_left['bbox'][0], 2)
                frame_data['right_left_y1'] = round(rra_left['bbox'][1], 2)
                frame_data['right_left_x2'] = round(rra_left['bbox'][2], 2)
                frame_data['right_left_y2'] = round(rra_left['bbox'][3], 2)
            else:
                frame_data['right_left_x_centroid'] = 'NA'
                frame_data['right_left_y_centroid'] = 'NA'
                frame_data['right_left_x1'] = 'NA'
                frame_data['right_left_y1'] = 'NA'
                frame_data['right_left_x2'] = 'NA'
                frame_data['right_left_y2'] = 'NA'
            
            if 'RRA-right' in frame_objects and frame_objects['RRA-right']:
                rra_right = frame_objects['RRA-right'][0]
                frame_data['right_right_x_centroid'] = round(rra_right['center_x'], 2)
                frame_data['right_right_y_centroid'] = round(rra_right['center_y'], 2)
                frame_data['right_right_x1'] = round(rra_right['bbox'][0], 2)
                frame_data['right_right_y1'] = round(rra_right['bbox'][1], 2)
                frame_data['right_right_x2'] = round(rra_right['bbox'][2], 2)
                frame_data['right_right_y2'] = round(rra_right['bbox'][3], 2)
            else:
                frame_data['right_right_x_centroid'] = 'NA'
                frame_data['right_right_y_centroid'] = 'NA'
                frame_data['right_right_x1'] = 'NA'
                frame_data['right_right_y1'] = 'NA'
                frame_data['right_right_x2'] = 'NA'
                frame_data['right_right_y2'] = 'NA'
            
            # Initialize all 10 object slots with NA values
            for i in range(1, 11):
                frame_data[f'object_{i}_name'] = 'NA'
                frame_data[f'object_{i}_x_center'] = 'NA'
                frame_data[f'object_{i}_y_center'] = 'NA'
            
            # Fill object data in consistent columns based on class mapping
            # Skip hands AND the four arm parts (LRA-left, LRA-right, RRA-left, RRA-right)
            arm_parts = ['LRA-left', 'LRA-right', 'RRA-left', 'RRA-right']
            for class_name in frame_objects:
                if class_name not in ['Right_Robotic_Arm', 'Left_Robotic_Arm'] and class_name not in arm_parts:
                    # Get the consistent column for this object class
                    column_num = self.get_object_column(class_name)
                    
                    if column_num is not None:
                        # Take the first detection of this class
                        obj = frame_objects[class_name][0]
                        
                        frame_data[f'object_{column_num}_name'] = class_name
                        frame_data[f'object_{column_num}_x_center'] = round(obj['center_x'], 2)
                        frame_data[f'object_{column_num}_y_center'] = round(obj['center_y'], 2)
            
            frame_data_list.append(frame_data)
            
            # Create labels for annotation
            labels = [
                f"{self.model.names[int(class_id)]}" 
                for _, _, _, class_id, tracker_id, *_ in detections
            ]
            
            # Annotate frame
            annotated_frame = self.box_annotator.annotate(
                scene=frame.copy(),
                detections=detections
            )
            
            annotated_frame = self.label_annotator.annotate(
                scene=annotated_frame,
                detections=detections,
                labels=labels
            )
            
            # Write frame to video
            if output_path:
                out.write(annotated_frame)
                cv2.imwrite(f"{output_path}/frame_{frame_id:06d}.jpg", annotated_frame)
                
            processed_frame_id += 1
            frame_id += 1
            
        cap.release()
    
        if output_path:
            out.release()
            print(f"Video saved to: {video_output_path}")
            print(f"Output video FPS: {target_fps}")
        
        return pd.DataFrame(frame_data_list)

def main():
    # Use your trained model
    model_path = 'models/trained_models/object_detector_15_classes/weights/best.pt'
    tracker = RoboticTracker(model_path)
    
    # Process your test video
    video_path = 'data/raw_videos/sort_laundry.mp4'
    output_path = 'outputs/tracking_sort_laundry'
    
    print("Starting video processing with tracking...")
    frame_data_df = tracker.process_video(video_path, output_path)
    
    # Save per-frame data
    frame_data_df.to_csv('outputs/tracking_sort_laundry.csv', index=False)
    print(f"\nFrame centroids saved to outputs/tracking_pen.csv")
    
    print(f"Total frames processed: {len(frame_data_df)}")
    
    # Show summary
    print("\nData Summary:")
    print(f"Columns: {list(frame_data_df.columns)}")
    print(f"Sample data shape: {frame_data_df.shape}")
    
    # Display first few rows
    print("\nFirst 3 rows of data:")
    print(frame_data_df.head(3).to_string(index=False))
    
    # Show how many frames each object appears in
    print("\n=== Object Detection Statistics ===")
    for col in range(1, 11):
        obj_col = f'object_{col}_name'
        if obj_col in frame_data_df.columns:
            detected_frames = (frame_data_df[obj_col] != 'NA').sum()
            if detected_frames > 0:
                obj_names = frame_data_df[frame_data_df[obj_col] != 'NA'][obj_col].unique()
                print(f"object_{col} ({obj_names[0]}): detected in {detected_frames}/{len(frame_data_df)} frames")

if __name__ == "__main__":
    main()