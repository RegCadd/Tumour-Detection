import numpy as np
import cv2
import os
import time
import matplotlib.pyplot as plt
from tqdm import tqdm
from pathlib import Path
from albumentations import (
    Compose, RandomBrightnessContrast, HorizontalFlip, VerticalFlip, 
    Rotate, ElasticTransform, GridDistortion, OpticalDistortion,
    RandomSizedCrop, Resize, GaussNoise, Blur
)

def create_augmentation_pipeline(severity='medium'):
    if severity == 'light':
        return Compose([
            HorizontalFlip(p=0.5),
            VerticalFlip(p=0.3),
            Rotate(limit=10, p=0.5),
            RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
            Resize(230, 230, always_apply=True)
        ])
    
    elif severity == 'medium':
        return Compose([
            HorizontalFlip(p=0.5),
            VerticalFlip(p=0.5),
            Rotate(limit=20, p=0.7),
            RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.7),
            GaussNoise(var_limit=(5.0, 20.0), p=0.3),
            Blur(blur_limit=3, p=0.3),
            GridDistortion(p=0.3),
            Resize(230, 230, always_apply=True)
        ])
    
    elif severity == 'strong':
        return Compose([
            HorizontalFlip(p=0.5),
            VerticalFlip(p=0.5),
            Rotate(limit=30, p=0.7),
            RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7),
            GaussNoise(p=0.4),
            Blur(blur_limit=5, p=0.4),
            ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=0.3),
            GridDistortion(p=0.4),
            OpticalDistortion(distort_limit=0.2, shift_limit=0.15, p=0.3),
            Resize(230, 230, always_apply=True)
        ])
    
    else:
        raise ValueError(f"Invalid severity level: {severity}")

def visualize_augmentations(image, aug_pipeline, num_samples=5):
    plt.figure(figsize=(15, 8))
    
    # Original image
    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title('Original Image')
    plt.axis('off')
    
    # Augmented images
    for i in range(num_samples):
        augmented = aug_pipeline(image=image)['image']
        plt.subplot(2, 3, i+2)
        plt.imshow(cv2.cvtColor(augmented, cv2.COLOR_BGR2RGB))
        plt.title(f'Augmented {i+1}')
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('augmentation_examples.png')
    plt.close()

def augment_images(source_directory, destination_directory, samples_per_image, severity='medium'):
    # Create augmentation pipeline
    aug_pipeline = create_augmentation_pipeline(severity)
    
    # Create destination directory if it doesn't exist
    os.makedirs(destination_directory, exist_ok=True)
    
    # Get list of image files
    files = [f for f in os.listdir(source_directory) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    # Visualize augmentations for a sample image
    if files:
        sample_img = cv2.imread(os.path.join(source_directory, files[0]))
        if sample_img is not None:
            visualize_augmentations(sample_img, aug_pipeline)
    
    # Process each image
    print(f"Augmenting {len(files)} images from {source_directory}")
    
    for filename in tqdm(files, desc=f"Augmenting {Path(source_directory).name}"):
        image_path = os.path.join(source_directory, filename)
        image = cv2.imread(image_path)
        
        if image is None:
            print(f"Could not read image: {image_path}")
            continue
        
        # Generate augmented images
        base_filename = os.path.splitext(filename)[0]
        
        for i in range(samples_per_image):
            try:
                augmented = aug_pipeline(image=image)['image']
                output_filename = f"aug_{base_filename}_{i+1}.jpg"
                output_path = os.path.join(destination_directory, output_filename)
                cv2.imwrite(output_path, augmented)
            except Exception as e:
                print(f"Error augmenting {filename}: {str(e)}")
    
    print(f"Generated {len(files) * samples_per_image} augmented images in {destination_directory}")

def plot_class_distribution(data_dir):
    # Get original data directories
    original_yes_dir = os.path.join(data_dir, 'yes')
    original_no_dir = os.path.join(data_dir, 'no')
    
    # Get augmented data directories
    augmented_yes_dir = os.path.join(data_dir, 'augmented_datayes')
    augmented_no_dir = os.path.join(data_dir, 'augmented_datano')
    
    # Count images
    original_yes_count = len([f for f in os.listdir(original_yes_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    original_no_count = len([f for f in os.listdir(original_no_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    
    augmented_yes_count = len([f for f in os.listdir(augmented_yes_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    augmented_no_count = len([f for f in os.listdir(augmented_no_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    
    # Plot
    plt.figure(figsize=(12, 8))
    
    # Original data
    plt.subplot(1, 2, 1)
    plt.bar(['Tumor', 'No Tumor'], [original_yes_count, original_no_count], color=['red', 'green'])
    plt.title('Original Data')
    plt.ylabel('Number of Images')
    # Set y-axis to start at 0
    plt.ylim(bottom=0)
    for i, v in enumerate([original_yes_count, original_no_count]):
        plt.text(i, v + 5, str(v), ha='center')
    
    # Augmented data Create a separate subplot with its own scaling
    plt.subplot(1, 2, 2)
    plt.bar(['Tumor', 'No Tumor'], [augmented_yes_count, augmented_no_count], color=['red', 'green'])
    plt.title('After Augmentation')
    plt.ylabel('Number of Images')
    # Set y-axis to start at 0
    plt.ylim(bottom=0)
    for i, v in enumerate([augmented_yes_count, augmented_no_count]):
        plt.text(i, v + 5, str(v), ha='center')
    
    plt.tight_layout()
    plt.savefig(os.path.join(data_dir, 'class_distribution.png'))
    plt.close()

def main():
    # Define base directories
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(base_dir, 'brain_tumor_dataset')
    
    # Define class directories
    yes_path = os.path.join(dataset_dir, 'yes')
    no_path = os.path.join(dataset_dir, 'no')
    
    # Define output directories and directly save to final directories
    augmented_yes_dir = os.path.join(dataset_dir, 'augmented_datayes')
    augmented_no_dir = os.path.join(dataset_dir, 'augmented_datano')
    
    # Create output directories
    os.makedirs(augmented_yes_dir, exist_ok=True)
    os.makedirs(augmented_no_dir, exist_ok=True)
    
    # Start timing
    start_time = time.time()
    
    # Calculate augmentation factors to balance classes
    yes_count = len([f for f in os.listdir(yes_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    no_count = len([f for f in os.listdir(no_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    
    print(f"Original class distribution: Tumor: {yes_count}, No Tumor: {no_count}")
    
    target_count = 5000  #target augment for both yes and no i.e. 5000 will produce 5000 yes and 5000 no
    
    # Calculate samples per image to achieve the target count
    total_original = yes_count + no_count
    multiplier = target_count / total_original
    
    yes_samples_per_image = max(1, int(multiplier * (total_original / yes_count)))
    no_samples_per_image = max(1, int(multiplier * (total_original / no_count)))
    
    print(f"Augmentation factors: Tumor: {yes_samples_per_image}x, No Tumor: {no_samples_per_image}x")
    
    # Augment images directly to the final directories
    print("Starting augmentation for tumor (yes) images...")
    augment_images(yes_path, augmented_yes_dir, yes_samples_per_image, severity='strong')
    
    print("Starting augmentation for non-tumor (no) images...")
    augment_images(no_path, augmented_no_dir, no_samples_per_image, severity='strong')
    
    # Calculate elapsed time
    end_time = time.time()
    execution_time = end_time - start_time
    
    # Calculate elapsed time
    hours, remainder = divmod(execution_time, 3600)
    minutes, seconds = divmod(remainder, 60)
    elapsed_time_str = f"{int(hours)}h {int(minutes)}m {seconds:.1f}s"
    
    print(f"Elapsed time for augmentation: {elapsed_time_str}")
    
    # Summarize augmented data
    augmented_yes_count = len([f for f in os.listdir(augmented_yes_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    augmented_no_count = len([f for f in os.listdir(augmented_no_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    
    total_augmented = augmented_yes_count + augmented_no_count
    yes_percentage = (augmented_yes_count * 100.0) / total_augmented
    no_percentage = (augmented_no_count * 100.0) / total_augmented
    
    print(f"Augmentation complete!")
    print(f"Total augmented images: {total_augmented}")
    print(f"Tumor images: {augmented_yes_count} ({yes_percentage:.2f}%)")
    print(f"Non-tumor images: {augmented_no_count} ({no_percentage:.2f}%)")
    
    # Plot class distribution before and after augmentation
    plot_class_distribution(dataset_dir)

if __name__ == "__main__":
    main()