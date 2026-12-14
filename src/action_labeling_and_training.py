

# action_labeling_and_training.py
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

class CleanFeatureEngineer:
    """
    Feature engineering that uses ALL features from the dataset
    """
    
    def __init__(self):
        pass
    
    def extract_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract ALL features from the dataset except the label column
        """
        print("🔧 Using ALL features from dataset...")
        
        # Exclude non-feature columns
        exclude_columns = ['timestamp', 'video_id', 'actions']
        
        # Get all feature columns (all columns except excluded ones)
        all_features = [col for col in df.columns if col not in exclude_columns]
        
        print(f"✅ Using ALL {len(all_features)} features from dataset")
        print(f"📋 Features: {all_features}")
        
        # Return all features
        features_df = df[all_features].copy()
        
        # Clean any remaining NaN values
        features_df = features_df.fillna(method='ffill').fillna(method='bfill').fillna(0)
        
        print(f"✅ Final dataset: {features_df.shape[1]} features, {features_df.shape[0]} samples")
        return features_df

class CleanActionClassifier:
    """
    Clean action classifier using ALL features with Random Forest
    """
    
    def __init__(self):
        self.feature_engineer = CleanFeatureEngineer()
        self.model = None
        self.scaler = None
        self.label_encoder = None
        self.selected_features = None
        self.action_descriptions = {
            '0': 'Both Idle',
            '10': 'Left hand Moving empty',
            '11': 'Right hand Moving empty',
            '20': 'Left hand Grasping',
            '21': 'Right hand Grasping',
            '30': 'Left hand Moving with object',
            '31': 'Right hand Moving with object',
            '40': 'Left hand Leaving object',
            '41': 'Right hand Leaving object',
            '50': 'Left hand passing to right hand',
            '51': 'Right hand receiving from left hand',
            '52': 'Right hand passing to left hand',
            '53': 'Left hand receiving from right hand'
        }
    
    def get_action_description(self, action_code):
        """Get human-readable description for action code"""
        return self.action_descriptions.get(str(action_code), f"Unknown Action ({action_code})")
    
    def prepare_training_data(self, df: pd.DataFrame, label_column: str = 'actions'):
        """Prepare training data using ALL features"""
        print("📊 Preparing training data with ALL features...")
        
        # Extract ALL features
        features_df = self.feature_engineer.extract_all_features(df)
        
        # Merge with labels
        merged_df = pd.concat([features_df, df[[label_column]]], axis=1)
        
        # Clean NaN handling
        initial_rows = len(merged_df)
        merged_df = merged_df.replace([np.inf, -np.inf], np.nan).dropna()
        final_rows = len(merged_df)
        
        print(f"🧹 Cleaned: {initial_rows - final_rows} rows removed, {final_rows} remaining")
        
        # Separate features and labels
        X = merged_df.drop(columns=[label_column])
        y = merged_df[label_column]
        
        # Store all feature names
        self.selected_features = X.columns.tolist()
        
        return X, y, merged_df
    
    def train_clean_model(self, X: pd.DataFrame, y: pd.Series):
        """Train Random Forest model using ALL features"""
        print("🎯 Training Random Forest model with ALL features...")
        
        # Encode labels
        self.label_encoder = LabelEncoder()
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Convert classes to strings for classification report
        class_names = [str(cls) for cls in self.label_encoder.classes_]
        class_descriptions = [self.get_action_description(cls) for cls in class_names]
        
        print(f"📈 Classes: {len(class_names)}")
        print(f"📊 Class descriptions:")
        for code, desc in zip(class_names, class_descriptions):
            print(f"   {code}: {desc}")
        
        print(f"📊 Distribution: {pd.Series(y_encoded).value_counts().sort_index().to_dict()}")
        print(f"🔧 Using ALL {len(self.selected_features)} features for training")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
        )
        
        # Scale features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Random Forest configuration optimized for many features
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=3,
            min_samples_leaf=1,
            max_features='sqrt',  # Good for high-dimensional data
            bootstrap=True,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'
        )
        
        # Train model
        print("🚀 Training Random Forest model...")
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluation
        y_pred = self.model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"✅ Model Accuracy: {accuracy:.4f}")
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': self.selected_features,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\n🔝 Top 15 Feature Importances:")
        print(feature_importance.head(15).to_string(index=False))
        
        # Detailed classification report
        print("\n📋 Classification Report:")
        print(classification_report(y_test, y_pred, target_names=class_descriptions))
        
        # Create confusion matrix visualization
        self.plot_confusion_matrix(y_test, y_pred, class_descriptions)
        
        # Plot feature importance
        self.plot_feature_importance(feature_importance)
        
        return X_test_scaled, y_test, y_pred
    
    def plot_confusion_matrix(self, y_true, y_pred, class_descriptions):
        """Plot and save confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_descriptions, yticklabels=class_descriptions)
        plt.title('Confusion Matrix - Random Forest (All Features)')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        # Save the plot
        os.makedirs('models', exist_ok=True)
        plt.savefig('models/confusion_matrix_rf_all_features.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✅ Confusion matrix saved: models/confusion_matrix_rf_all_features.png")
    
    def plot_feature_importance(self, feature_importance):
        """Plot and save feature importance"""
        plt.figure(figsize=(12, 8))
        top_features = feature_importance.head(20)
        
        plt.barh(range(len(top_features)), top_features['importance'][::-1])
        plt.yticks(range(len(top_features)), top_features['feature'][::-1])
        plt.xlabel('Feature Importance')
        plt.title('Top 20 Feature Importances - Random Forest')
        plt.tight_layout()
        
        plt.savefig('models/feature_importance_rf.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✅ Feature importance plot saved: models/feature_importance_rf.png")
    
    def save_clean_model(self):
        """Save the clean model"""
        if self.model is not None:
            os.makedirs('models', exist_ok=True)
            
            joblib.dump(self.model, 'models/action_model_rf.pkl')
            joblib.dump(self.scaler, 'models/scaler_rf.pkl')
            joblib.dump(self.label_encoder, 'models/label_encoder_rf.pkl')
            joblib.dump(self.selected_features, 'models/features_rf.pkl')
            joblib.dump(self.action_descriptions, 'models/descriptions.pkl')
            
            print("✅ Random Forest model with ALL features saved:")
            print(f"   - Model: models/action_model_rf.pkl")
            print(f"   - Scaler: models/scaler_rf.pkl")
            print(f"   - Label encoder: models/label_encoder_rf.pkl")
            print(f"   - Features: models/features_rf.pkl ({len(self.selected_features)} features)")
            print(f"   - Action descriptions: models/action_descriptions.pkl")
        else:
            print("❌ No model to save")

def main():
    """Main clean execution"""
    print("=" * 60)
    print("ACTION RECOGNITION SYSTEM - RANDOM FOREST")
    print("USING ALL FEATURES FROM DATASET")
    print("=" * 60)
    
    # Load data
    data_path = './outputs/action_features_inner_final.csv'
    
    if not os.path.exists(data_path):
        print(f"❌ Data file not found: {data_path}")
        return
    
    df = pd.read_csv(data_path)
    print(f"📁 Data loaded: {df.shape}")
    
    # Check if actions column exists
    if 'actions' not in df.columns:
        print("❌ 'actions' column not found in the dataset")
        print(f"Available columns: {list(df.columns)}")
        return
    
    # Check action distribution
    print(f"📊 Action distribution in dataset:")
    action_counts = df['actions'].value_counts().sort_index()
    for action, count in action_counts.items():
        desc = CleanActionClassifier().get_action_description(str(action))
        print(f"   {action}: {desc} - {count} frames")
    
    # Initialize system
    clean_system = CleanActionClassifier()
    
    # Prepare data
    X, y, processed_df = clean_system.prepare_training_data(df)
    
    if len(X) == 0:
        print("❌ No data available after preprocessing")
        return
    
    print(f"✅ Features ready: {X.shape}")
    print(f"✅ Labels ready: {y.shape}")
    
    # Train model
    X_test, y_test, y_pred = clean_system.train_clean_model(X, y)
    
    # Save model
    clean_system.save_clean_model()
    
    print("🎉 Random Forest training with ALL features completed!")

if __name__ == "__main__":
    main()