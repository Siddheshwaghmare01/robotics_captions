
import cv2
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os
from add_features_to_actions import ProfessionalFeatureGenerator

class VideoActionEvaluator:
    """
    Evaluate actions on new videos using trained Random Forest model with ALL features
    """
    
    def __init__(self, model_dir='models'):
        self.model_dir = model_dir
        self.model = None
        self.scaler = None
        self.label_encoder = None
        self.selected_features = None
        self.action_descriptions = None
        self.feature_generator = ProfessionalFeatureGenerator()
        
    def load_model(self):
        """Load trained Random Forest model and components"""
        try:
            self.model = joblib.load('models/action_model_rf.pkl')
            self.scaler = joblib.load('models/scaler_rf.pkl')
            self.label_encoder = joblib.load('models/label_encoder_rf.pkl')
            self.selected_features = joblib.load('models/features_rf.pkl')
            self.action_descriptions = joblib.load('models/action_descriptions.pkl')
            
            # Convert class names to strings for consistency
            self.class_names = [str(cls) for cls in self.label_encoder.classes_]
            
            print("✅ Model loaded successfully")
            print(f"📊 Available actions:")
            for code in self.class_names:
                desc = self.action_descriptions.get(code, f"Unknown ({code})")
                print(f"   {code}: {desc}")
            print(f"🔧 Using ALL {len(self.selected_features)} features")
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise
    
    def get_action_description(self, action_code):
        """Get human-readable description for action code"""
        return self.action_descriptions.get(str(action_code), f"Unknown Action ({action_code})")
    
    def extract_features_for_evaluation(self, tracking_df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract ALL features for evaluation exactly as done during training
        """
        print("🔧 Generating ALL features for evaluation...")
        
        # Generate all features using the feature generator
        enhanced_df = self.feature_generator.generate_all_features(tracking_df)
        
        # Select EXACTLY the same features used during training
        available_features = [f for f in self.selected_features if f in enhanced_df.columns]
        missing_features = [f for f in self.selected_features if f not in enhanced_df.columns]
        
        if missing_features:
            print(f"⚠️  Missing {len(missing_features)} features: {missing_features}")
            # Fill missing features with 0 to maintain feature dimension
            for feature in missing_features:
                enhanced_df[feature] = 0
        
        # Select and clean features - use EXACTLY the same features as training
        features_df = enhanced_df[available_features].copy()
        
        # Ensure we have all features in the same order as during training
        features_df = features_df.reindex(columns=self.selected_features, fill_value=0)
        
        # Convert any string 'NA' values to numeric 0
        for col in features_df.columns:
            if features_df[col].dtype == object:
                features_df[col] = pd.to_numeric(features_df[col], errors='coerce')
        
        features_df = features_df.fillna(method='ffill').fillna(method='bfill').fillna(0)
        
        print(f"✅ Evaluation features: {features_df.shape} (using ALL {len(features_df.columns)} features)")
        return features_df
    
    def predict_actions(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """
        Predict actions using trained Random Forest model
        """
        print("🎯 Predicting actions...")
        
        # Scale features using the same scaler from training
        features_scaled = self.scaler.transform(features_df)
        
        # Predict
        predictions_encoded = self.model.predict(features_scaled)
        probabilities = self.model.predict_proba(features_scaled)
        
        # Decode predictions
        predictions = self.label_encoder.inverse_transform(predictions_encoded)
        # Convert to string for consistency
        predictions = [str(pred) for pred in predictions]
        
        # Get action descriptions
        action_descriptions = [self.get_action_description(pred) for pred in predictions]
        
        # Create results dataframe
        results_df = pd.DataFrame({
            'frame_number': np.arange(len(features_df)),
            'timestamp': np.arange(len(features_df)) * 0.1,  # 10 FPS
            'predicted_action_code': predictions,
            'predicted_action': action_descriptions,
            'confidence': np.max(probabilities, axis=1)
        })
        
        # Add probability for each class
        for i, class_name in enumerate(self.class_names):
            class_desc = self.get_action_description(class_name)
            results_df[f'prob_{class_desc}'] = probabilities[:, i]
        
        print(f"✅ Predictions completed: {len(results_df)} frames")
        return results_df
    
    def create_annotated_video(self, video_path: str, tracking_df: pd.DataFrame, 
                         predictions_df: pd.DataFrame, output_path: str):
        """
        Create annotated video with action predictions in caption format
        """
        print("🎥 Creating annotated video...")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ Error opening video: {video_path}")
            return
        
        original_fps = int(cap.get(cv2.CAP_PROP_FPS))
        target_fps = 10
        frame_skip = max(1, original_fps // target_fps)
        
        # Video writer setup
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, target_fps, (width, height))
        
        frame_id = 0
        processed_frame_id = 0
        
        # Updated action descriptions mapping
        action_descriptions = {
            '0': 'Both Arms Idle',
            '10': 'Pick up the object from destination - left arm',
            '11': 'Pick up the object from destination - right arm',
            '20': 'Pick up the object from destination - left arm',
            '21': 'Pick up the object from destination - right arm',
            '30': 'Place the object at destination - left arm',
            '31': 'Place the object at destination - right arm',
            '40': 'Pick up the object from destination - left arm',
            '41': 'Pick up the object from destination - right arm',
            '50': 'Left Arm passing the object',
            '51': 'Right arm receiving the object',
            '52': 'Right Arm passing the object',
            '53': 'Left Arm receiving the object'
        }
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Skip frames to match 10 FPS
            if frame_id % frame_skip != 0:
                frame_id += 1
                continue
            
            # Get prediction for this frame
            if processed_frame_id < len(predictions_df):
                pred_row = predictions_df.iloc[processed_frame_id]
                action_code = str(pred_row['predicted_action_code'])
                action_desc = action_descriptions.get(action_code, f"Unknown Action ({action_code})")
                confidence = pred_row['confidence']
                
                # Use white color for all text
                text_color = (255, 255, 255)  # White
                
                # Add confidence score in top right corner with small black background
                confidence_text = f"Conf: {confidence:.2f}"
                confidence_font_scale = 0.7  # Reduced from 0.8
                confidence_thickness = 1     # Reduced from 2
                
                # Calculate confidence text size and position
                (confidence_width, confidence_height), baseline = cv2.getTextSize(
                    confidence_text, cv2.FONT_HERSHEY_SIMPLEX, confidence_font_scale, confidence_thickness
                )
                
                # Ensure confidence text doesn't go out of frame
                confidence_x = min(width - confidence_width - 15, width - 20)
                confidence_x = max(confidence_x, 0)  # Ensure it doesn't go negative
                
                # Add small black background for confidence
                confidence_bg_x1 = confidence_x - 5
                confidence_bg_y1 = 15
                confidence_bg_x2 = confidence_x + confidence_width + 5
                confidence_bg_y2 = 15 + confidence_height + 10
                
                # Ensure background stays within frame
                confidence_bg_x1 = max(confidence_bg_x1, 0)
                confidence_bg_x2 = min(confidence_bg_x2, width)
                
                cv2.rectangle(frame, 
                            (confidence_bg_x1, confidence_bg_y1),
                            (confidence_bg_x2, confidence_bg_y2), 
                            (0, 0, 0), -1)
                
                # Add confidence text in white
                cv2.putText(frame, confidence_text, (confidence_x, 15 + confidence_height + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, confidence_font_scale, text_color, confidence_thickness, cv2.LINE_AA)
                
                # Add action caption at bottom center (like movie subtitles)
                caption_font_scale = 0.7  # Reduced from 0.9
                caption_thickness = 1     # Reduced from 2
                caption_text = f"{action_desc}"
                
                # Calculate caption text size and position
                (caption_width, caption_height), baseline = cv2.getTextSize(
                    caption_text, cv2.FONT_HERSHEY_SIMPLEX, caption_font_scale, caption_thickness
                )
                
                # If caption is too wide for the frame, reduce font size further
                max_caption_width = width - 40  # Leave 20px margin on each side
                while caption_width > max_caption_width and caption_font_scale > 0.5:
                    caption_font_scale -= 0.05
                    (caption_width, caption_height), baseline = cv2.getTextSize(
                        caption_text, cv2.FONT_HERSHEY_SIMPLEX, caption_font_scale, caption_thickness
                    )
                
                # Calculate caption position ensuring it stays within frame
                caption_x = (width - caption_width) // 2
                caption_x = max(caption_x, 10)  # Ensure minimum left margin
                caption_x = min(caption_x, width - caption_width - 10)  # Ensure minimum right margin
                
                # Add small black background for caption
                caption_bg_x1 = caption_x - 10
                caption_bg_y1 = height - caption_height - 30
                caption_bg_x2 = caption_x + caption_width + 10
                caption_bg_y2 = height - 10
                
                # Ensure caption background stays within frame
                caption_bg_x1 = max(caption_bg_x1, 0)
                caption_bg_x2 = min(caption_bg_x2, width)
                
                cv2.rectangle(frame, 
                            (caption_bg_x1, caption_bg_y1),
                            (caption_bg_x2, caption_bg_y2), 
                            (0, 0, 0), -1)
                
                # Add caption text in white
                caption_y = height - 15
                
                cv2.putText(frame, caption_text, (caption_x, caption_y),
                        cv2.FONT_HERSHEY_SIMPLEX, caption_font_scale, text_color, caption_thickness, cv2.LINE_AA)
            
            # Write frame
            out.write(frame)
            processed_frame_id += 1
            frame_id += 1
        
        cap.release()
        out.release()
        print(f"✅ Annotated video saved: {output_path}")
    
    def create_analysis_plots(self, predictions_df: pd.DataFrame, output_dir: str):
        """
        Create analysis plots and graphs with action descriptions
        """
        print("📊 Creating analysis plots...")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Plot 1: Action distribution over time
        plt.figure(figsize=(14, 6))
        
        time_values = predictions_df['timestamp']
        
        plt.plot(time_values, predictions_df['confidence'], 'b-', alpha=0.7, linewidth=2, label='Confidence')
        plt.xlabel('Time (seconds)', fontsize=12)
        plt.ylabel('Confidence', fontsize=12)
        plt.title('Action Prediction Confidence Over Time (All Features)', fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1.0)
        plt.savefig(f'{output_dir}/confidence_over_time.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Plot 2: Action distribution pie chart
        plt.figure(figsize=(12, 10))
        action_counts = predictions_df['predicted_action'].value_counts()
        plt.pie(action_counts.values, labels=action_counts.index, autopct='%1.1f%%', 
                startangle=90, textprops={'fontsize': 9})
        plt.title('Action Distribution (All Features)', fontsize=14)
        plt.savefig(f'{output_dir}/action_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Plot 3: Action transitions
        plt.figure(figsize=(16, 8))
        
        # Create numeric mapping for actions for plotting
        unique_actions = predictions_df['predicted_action'].unique()
        action_mapping = {action: i for i, action in enumerate(unique_actions)}
        numeric_actions = predictions_df['predicted_action'].map(action_mapping)
        
        plt.plot(time_values, numeric_actions, 'ro-', markersize=6, linewidth=2, alpha=0.7)
        plt.yticks(list(action_mapping.values()), list(action_mapping.keys()), fontsize=8)
        plt.xlabel('Time (seconds)', fontsize=12)
        plt.ylabel('Action', fontsize=12)
        plt.title('Action Transitions Over Time (All Features)', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.savefig(f'{output_dir}/action_transitions.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Plot 4: Confidence distribution by action
        plt.figure(figsize=(14, 8))
        predictions_df.boxplot(column='confidence', by='predicted_action', grid=False)
        plt.title('Confidence Distribution by Action (All Features)', fontsize=14)
        plt.suptitle('')  # Remove automatic title
        plt.xticks(rotation=45, ha='right')
        plt.ylabel('Confidence')
        plt.savefig(f'{output_dir}/confidence_by_action.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Plot 5: Action duration analysis
        plt.figure(figsize=(12, 6))
        action_durations = predictions_df.groupby('predicted_action').size()
        action_durations.plot(kind='bar', color='skyblue')
        plt.title('Action Duration (Number of Frames) - All Features', fontsize=14)
        plt.xlabel('Action')
        plt.ylabel('Number of Frames')
        plt.xticks(rotation=45, ha='right')
        plt.grid(True, alpha=0.3)
        plt.savefig(f'{output_dir}/action_durations.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Analysis plots saved to: {output_dir}")

def evaluate_new_video(video_path: str, tracking_csv_path: str, output_dir: str = 'outputs/evaluation'):
    """
    Complete evaluation pipeline for new videos
    """
    print("=" * 70)
    print("VIDEO ACTION EVALUATION PIPELINE - RANDOM FOREST")
    print("USING ALL FEATURES FROM TRAINING")
    print("=" * 70)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Initialize evaluator
    evaluator = VideoActionEvaluator()
    evaluator.load_model()
    
    # Load tracking data
    print("📁 Loading tracking data...")
    tracking_df = pd.read_csv(tracking_csv_path)
    print(f"✅ Tracking data loaded: {tracking_df.shape}")
    
    # Extract features
    features_df = evaluator.extract_features_for_evaluation(tracking_df)
    
    # Predict actions
    predictions_df = evaluator.predict_actions(features_df)
    
    # Create annotated video
    video_output_path = f'{output_dir}/annotated_video_{timestamp}.mp4'
    evaluator.create_annotated_video(video_path, tracking_df, predictions_df, video_output_path)
    
    # Create analysis plots
    plots_dir = f'{output_dir}/analysis_{timestamp}'
    evaluator.create_analysis_plots(predictions_df, plots_dir)
    
    # Save predictions CSV
    csv_output_path = f'{output_dir}/action_predictions_{timestamp}.csv'
    predictions_df.to_csv(csv_output_path, index=False)
    
    # Generate summary report
    generate_summary_report(predictions_df, output_dir, timestamp)
    
    print(f"\n🎉 Evaluation completed!")
    print(f"📁 Output directory: {output_dir}")
    print(f"🎥 Annotated video: {video_output_path}")
    print(f"📊 Analysis plots: {plots_dir}")
    print(f"📄 Predictions CSV: {csv_output_path}")

def generate_summary_report(predictions_df: pd.DataFrame, output_dir: str, timestamp: str):
    """Generate a summary report of the evaluation"""
    report_path = f'{output_dir}/evaluation_summary_{timestamp}.txt'
    
    with open(report_path, 'w') as f:
        f.write("ACTION RECOGNITION EVALUATION SUMMARY (ALL FEATURES)\n")
        f.write("=" * 60 + "\n\n")
        
        f.write(f"Evaluation Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Frames Analyzed: {len(predictions_df)}\n")
        f.write(f"Total Duration: {len(predictions_df) * 0.1:.1f} seconds\n\n")
        
        f.write("ACTION DISTRIBUTION:\n")
        f.write("-" * 20 + "\n")
        action_counts = predictions_df['predicted_action'].value_counts()
        for action, count in action_counts.items():
            percentage = (count / len(predictions_df)) * 100
            duration = count * 0.1
            f.write(f"{action:40}: {count:4d} frames ({percentage:5.1f}%) - {duration:5.1f}s\n")
        
        f.write(f"\nCONFIDENCE STATISTICS:\n")
        f.write("-" * 20 + "\n")
        f.write(f"Average Confidence: {predictions_df['confidence'].mean():.3f}\n")
        f.write(f"Minimum Confidence: {predictions_df['confidence'].min():.3f}\n")
        f.write(f"Maximum Confidence: {predictions_df['confidence'].max():.3f}\n")
        f.write(f"Standard Deviation: {predictions_df['confidence'].std():.3f}\n")
        
        f.write(f"\nMOST COMMON ACTION:\n")
        f.write("-" * 18 + "\n")
        most_common_action = predictions_df['predicted_action'].mode()[0]
        most_common_count = (predictions_df['predicted_action'] == most_common_action).sum()
        f.write(f"Action: {most_common_action}\n")
        f.write(f"Frames: {most_common_count}\n")
        f.write(f"Duration: {most_common_count * 0.1:.1f} seconds\n")
        
        f.write(f"\nACTION SEQUENCE ANALYSIS:\n")
        f.write("-" * 25 + "\n")
        unique_actions = predictions_df['predicted_action'].unique()
        f.write(f"Total Unique Actions: {len(unique_actions)}\n")
        f.write(f"Action Transitions: {len(predictions_df) - 1}\n")
    
    print(f"✅ Summary report: {report_path}")

if __name__ == "__main__":
    # Example usage
    video_path = "data/raw_videos/pour_tea.mp4"
    tracking_csv = "outputs/tracking_pour_tea.csv"
    
    evaluate_new_video(video_path, tracking_csv)