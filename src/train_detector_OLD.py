#train_detector_OLD.py
import os
import yaml

def train_detector():
    # Load pre-trained model
    model = YOLO('yolov8m.pt')
    
    # VERIFICATION: Check dataset configuration
    with open('datasets/combined/data.yaml', 'r') as f:
        data_config = yaml.safe_load(f)
    
    print(f"Dataset classes: {data_config['names']}")
    print(f"Number of classes: {data_config['nc']}")
    
    # Train the model with GPU memory optimizations
    results = model.train(
        data='datasets/combined/data.yaml',
        epochs=20,
        imgsz=320,
        batch=4,
        patience=10,
        save=True,
        project='models/trained_models',
        name='object_detector_15_classes',  # Changed name to avoid overwrite
        workers=4,
        amp=False
    )
    
    # TEST THE MODEL ON TEST SET AFTER TRAINING
    print("\n=== Testing model on test set ===")
    test_results = model.val(
        data='datasets/roboflow_dataset/data.yaml',
        split='test'  # Explicitly specify to use test split
    )
    
    print(f"Test mAP50: {test_results.box.map50:.4f}")
    print(f"Test mAP50-95: {test_results.box.map:.4f}")
    print(f"Test Precision: {test_results.box.mp:.4f}")
    print(f"Test Recall: {test_results.box.mr:.4f}")
    
    return results, test_results

if __name__ == "__main__":
    train_detector()