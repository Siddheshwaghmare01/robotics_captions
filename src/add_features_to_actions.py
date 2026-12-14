

import pandas as pd
import numpy as np
from scipy.ndimage import uniform_filter1d
import os
from typing import Dict, List, Tuple

class ProfessionalFeatureGenerator:
    """
    Professional feature generator for robotic action recognition at 10 FPS
    Generates all features for verification before training
    """
    
    def __init__(self):
        pass
        
    def calculate_arm_centroid(self, df: pd.DataFrame, left_finger: str, right_finger: str) -> Tuple[np.ndarray, np.ndarray]:
        """Calculate arm centroid as midpoint between left and right fingers"""
        left_x = df[f"{left_finger}_x_centroid"].values
        left_y = df[f"{left_finger}_y_centroid"].values
        right_x = df[f"{right_finger}_x_centroid"].values
        right_y = df[f"{right_finger}_y_centroid"].values
        
        centroid_x = (left_x + right_x) / 2
        centroid_y = (left_y + right_y) / 2
        
        return centroid_x, centroid_y
    
    def calculate_gripper_distance(self, df: pd.DataFrame, arm_type: str) -> np.ndarray:
        """
        Calculate distance between gripper fingers using INNER EDGES of bounding boxes
        For left arm: distance between left_left (right edge) and left_right (left edge)
        For right arm: distance between right_left (right edge) and right_right (left edge)
        """
        if arm_type == 'left':
            # For left arm: left_left (right edge x2) to left_right (left edge x1)
            left_x = pd.to_numeric(df['left_left_x2'], errors='coerce').values  # Right edge of left finger
            right_x = pd.to_numeric(df['left_right_x1'], errors='coerce').values  # Left edge of right finger
            
            # Get y coordinates from centroids for vertical distance
            left_y = pd.to_numeric(df['left_left_y_centroid'], errors='coerce').values
            right_y = pd.to_numeric(df['left_right_y_centroid'], errors='coerce').values
            
        elif arm_type == 'right':
            # For right arm: right_left (right edge x2) to right_right (left edge x1)
            left_x = pd.to_numeric(df['right_left_x2'], errors='coerce').values  # Right edge of left finger
            right_x = pd.to_numeric(df['right_right_x1'], errors='coerce').values  # Left edge of right finger
            
            # Get y coordinates from centroids for vertical distance
            left_y = pd.to_numeric(df['right_left_y_centroid'], errors='coerce').values
            right_y = pd.to_numeric(df['right_right_y_centroid'], errors='coerce').values
        else:
            raise ValueError("arm_type must be 'left' or 'right'")
        
        # Calculate Euclidean distance
        distance = np.sqrt((left_x - right_x)**2 + (left_y - right_y)**2)
        
        # Handle missing values
        distance = np.where(np.isnan(distance), np.nan, distance)
        
        return distance
    
    def calculate_gripper_closure_ratio(self, distances: np.ndarray) -> np.ndarray:
        """
        Simplified GCR Calculation for 10 FPS
        Formula: GCR = 1 - (D_current / D_max)
        """
        valid_distances = distances[~np.isnan(distances)]
        d_max = np.max(valid_distances) if len(valid_distances) > 0 else 1.0
        
        gcr_values = []
        
        for i in range(len(distances)):
            d_current = distances[i]
            
            if np.isnan(d_current):
                gcr_values.append(np.nan)
            elif d_max > 1e-6:
                gcr = 1 - (d_current / d_max)
                gcr_values.append(gcr)
            else:
                gcr_values.append(0.0)
        
        return np.array(gcr_values)
    
    def calculate_object_approach_velocity(self, obj_centroid: Tuple[np.ndarray, np.ndarray], 
                                     arm_centroid: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        """
        Calculate Object Approach Velocity (OAV) for 10 FPS
        Formula: OAV = Δd/Δt 
        """
        obj_x, obj_y = obj_centroid
        arm_x, arm_y = arm_centroid
        
        distances = np.sqrt((obj_x - arm_x)**2 + (obj_y - arm_y)**2)
        velocities = np.full_like(distances, np.nan)
        
        for i in range(1, len(distances)):
            if not np.isnan(distances[i]) and not np.isnan(distances[i-1]):
                delta_d = distances[i] - distances[i-1]
                delta_t = 0.1
                velocities[i] = delta_d / delta_t
        
        return velocities
    
    def calculate_target_object_confidence(self, distances_to_objects: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Calculate Target Object Confidence (TOC)
        Formula: TOC = (d_2nd - d_1st) / d_1st
        """
        if len(distances_to_objects) < 2:
            return np.full(len(next(iter(distances_to_objects.values()))), np.nan)
            
        all_distances = np.column_stack(list(distances_to_objects.values()))
        sorted_distances = np.sort(all_distances, axis=1)
        
        d_1st = sorted_distances[:, 0]
        d_2nd = sorted_distances[:, 1]
        
        toc = np.full_like(d_1st, np.nan)
        mask = (d_1st > 1e-6) & (~np.isnan(d_1st)) & (~np.isnan(d_2nd))
        toc[mask] = (d_2nd[mask] - d_1st[mask]) / d_1st[mask]
        
        return toc
    
    def smooth_coordinates(self, df: pd.DataFrame, sigma: int = 2) -> pd.DataFrame:
        """Apply Gaussian smoothing to coordinates for 10 FPS"""
        df = df.copy()
        
        for col in df.columns:
            if any(term in col for term in ['_x_center', '_x_centroid', '_y_center', '_y_centroid', '_x1', '_x2', '_y1', '_y2']):
                values = df[col].values
                numeric_values = pd.to_numeric(values, errors='coerce')
                
                if not np.all(np.isnan(numeric_values)):
                    non_nan_mask = ~np.isnan(numeric_values)
                    non_nan_values = numeric_values[non_nan_mask]
                    
                    if len(non_nan_values) > 0:
                        smoothed_non_nan = uniform_filter1d(non_nan_values, size=sigma, mode='nearest')
                        smoothed_values = numeric_values.copy()
                        smoothed_values[non_nan_mask] = smoothed_non_nan
                        df[col] = smoothed_values
        
        return df
    
    def generate_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate all engineered features and add them to the original dataframe
        """
        print("🔧 Generating all professional features for 10 FPS...")
        
        # Create a copy and fill ALL missing/empty values with "NA"
        result_df = df.copy()
        
        # Fill ALL missing values with "NA" string
        result_df = result_df.fillna("NA")
        
        # Replace empty strings with "NA"
        result_df = result_df.replace('', 'NA')
        
        smoothed_df = self.smooth_coordinates(result_df)
        
        # Process left arm features
        print("  Processing left_arm features...")
        left_centroid_x, left_centroid_y = self.calculate_arm_centroid(smoothed_df, 'left_left', 'left_right')
        
        # Use INNER EDGES for left arm gripper distance
        left_gripper_distance = self.calculate_gripper_distance(smoothed_df, 'left')
        left_gcr = self.calculate_gripper_closure_ratio(left_gripper_distance)
        
        result_df['left_arm_gripper_distance'] = left_gripper_distance
        result_df['left_arm_GCR'] = left_gcr
        result_df['left_arm_centroid_x'] = left_centroid_x
        result_df['left_arm_centroid_y'] = left_centroid_y
        
        # Left arm object features
        left_distances_dict = {}
        for i in range(1, 6):
            obj_x_col = f'object_{i}_x_center'
            obj_y_col = f'object_{i}_y_center'
            
            if obj_x_col in smoothed_df.columns and obj_y_col in smoothed_df.columns:
                obj_x = pd.to_numeric(smoothed_df[obj_x_col], errors='coerce').values
                obj_y = pd.to_numeric(smoothed_df[obj_y_col], errors='coerce').values
                
                distance = np.sqrt((left_centroid_x - obj_x)**2 + (left_centroid_y - obj_y)**2)
                result_df[f'left_arm_object_{i}_distance'] = distance
                left_distances_dict[f'object_{i}'] = distance
                
                approach_velocity = self.calculate_object_approach_velocity(
                    (obj_x, obj_y), (left_centroid_x, left_centroid_y)
                )
                result_df[f'left_arm_object_{i}_approach_velocity'] = approach_velocity
            else:
                result_df[f'left_arm_object_{i}_distance'] = "NA"
                result_df[f'left_arm_object_{i}_approach_velocity'] = "NA"
        
        # Process right arm features
        print("  Processing right_arm features...")
        right_centroid_x, right_centroid_y = self.calculate_arm_centroid(smoothed_df, 'right_left', 'right_right')
        
        # Use INNER EDGES for right arm gripper distance
        right_gripper_distance = self.calculate_gripper_distance(smoothed_df, 'right')
        right_gcr = self.calculate_gripper_closure_ratio(right_gripper_distance)
        
        result_df['right_arm_gripper_distance'] = right_gripper_distance
        result_df['right_arm_GCR'] = right_gcr
        result_df['right_arm_centroid_x'] = right_centroid_x
        result_df['right_arm_centroid_y'] = right_centroid_y
        
        # Right arm object features
        right_distances_dict = {}
        for i in range(1, 6):
            obj_x_col = f'object_{i}_x_center'
            obj_y_col = f'object_{i}_y_center'
            
            if obj_x_col in smoothed_df.columns and obj_y_col in smoothed_df.columns:
                obj_x = pd.to_numeric(smoothed_df[obj_x_col], errors='coerce').values
                obj_y = pd.to_numeric(smoothed_df[obj_y_col], errors='coerce').values
                
                distance = np.sqrt((right_centroid_x - obj_x)**2 + (right_centroid_y - obj_y)**2)
                result_df[f'right_arm_object_{i}_distance'] = distance
                right_distances_dict[f'object_{i}'] = distance
                
                approach_velocity = self.calculate_object_approach_velocity(
                    (obj_x, obj_y), (right_centroid_x, right_centroid_y)
                )
                result_df[f'right_arm_object_{i}_approach_velocity'] = approach_velocity
            else:
                result_df[f'right_arm_object_{i}_distance'] = "NA"
                result_df[f'right_arm_object_{i}_approach_velocity'] = "NA"
        
        # TOC calculations
        print("  Calculating TOC features...")
        if len(left_distances_dict) >= 2:
            left_toc = self.calculate_target_object_confidence(left_distances_dict)
            result_df['left_arm_TOC'] = left_toc
        else:
            result_df['left_arm_TOC'] = "NA"
        
        if len(right_distances_dict) >= 2:
            right_toc = self.calculate_target_object_confidence(right_distances_dict)
            result_df['right_arm_TOC'] = right_toc
        else:
            result_df['right_arm_TOC'] = "NA"
        
        # Inter-arm and velocity features
        print("  Calculating inter-arm and velocity features...")
        inter_arm_distance = np.sqrt((left_centroid_x - right_centroid_x)**2 + 
                                    (left_centroid_y - right_centroid_y)**2)
        result_df['inter_arm_distance'] = inter_arm_distance
        
        delta_t = 0.1
        
        left_velocity = np.sqrt(
            (np.diff(left_centroid_x, prepend=0)/delta_t)**2 + 
            (np.diff(left_centroid_y, prepend=0)/delta_t)**2
        )
        right_velocity = np.sqrt(
            (np.diff(right_centroid_x, prepend=0)/delta_t)**2 + 
            (np.diff(right_centroid_y, prepend=0)/delta_t)**2
        )
        
        result_df['left_arm_velocity'] = left_velocity
        result_df['right_arm_velocity'] = right_velocity
        
        # Final pass: Fill any remaining NaN values with "NA"
        result_df = result_df.fillna("NA")
        
        print(f"✅ Generated features with ALL missing values as 'NA'")
        
        return result_df

    def filter_columns_for_training(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Filter columns to only include the specified ones for training
        """
        required_columns = [
            'timestamp',
            'object_1_x_center', 'object_1_y_center',
            'object_2_x_center', 'object_2_y_center', 
            'object_3_x_center', 'object_3_y_center',
            'object_4_x_center', 'object_4_y_center',
            'object_5_x_center', 'object_5_y_center',
            'left_arm_gripper_distance',
            'left_arm_object_1_distance', 'left_arm_object_2_distance',
            'left_arm_object_3_distance', 'left_arm_object_4_distance', 
            'left_arm_object_5_distance',
            'right_arm_gripper_distance',
            'right_arm_object_1_distance', 'right_arm_object_2_distance',
            'right_arm_object_3_distance', 'right_arm_object_4_distance', 
            'right_arm_object_5_distance',
            'inter_arm_distance',
            'left_arm_velocity', 'right_arm_velocity',
            'video_id', 'actions'
        ]
        
        # Only keep columns that exist in the dataframe and are in required_columns
        existing_columns = [col for col in required_columns if col in df.columns]
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            print(f"⚠️  Missing columns: {missing_columns}")
        
        filtered_df = df[existing_columns].copy()
        print(f"✅ Filtered to {len(existing_columns)} columns for training")
        
        return filtered_df

def main():
    """Main function to generate features and save to CSV"""
    print("=" * 70)
    print("PROFESSIONAL FEATURE GENERATION SYSTEM - 10 FPS")
    print("Generating all engineered features for verification")
    print("ALL MISSING VALUES FILLED WITH 'NA'")
    print("=" * 70)
    
    data_path = './outputs/action_feature_inner.csv'
    
    if not os.path.exists(data_path):
        print(f"❌ Data file not found: {data_path}")
        return
    
    df = pd.read_csv(data_path)
    print(f"📁 Original data loaded: {df.shape}")
    
    feature_generator = ProfessionalFeatureGenerator()
    enhanced_df = feature_generator.generate_all_features(df)
    
    # Filter columns for training
    training_df = feature_generator.filter_columns_for_training(enhanced_df)
    
    # Save the filtered training dataset
    output_path = './outputs/action_features_inner_final.csv'
    training_df.to_csv(output_path, index=False)
    
    print(f"✅ Training dataset saved to: {output_path}")
    print(f"📊 Final training data shape: {training_df.shape}")
    print(f"📋 Columns in final output: {list(training_df.columns)}")
    
    print("\n🎉 Feature generation completed!")
    print("✅ ALL missing values explicitly filled with 'NA'")
    print("✅ Only specified columns kept for training")
    print("✅ INNER EDGE gripper distance calculation implemented!")

if __name__ == "__main__":
    main()