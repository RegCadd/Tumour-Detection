import os
import shutil
import random
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt

def stratified_split(images, labels, split_ratios):
    unique_labels = list(set(labels))
    splits = {'train': [], 'val': [], 'test': []}
    
    for label in unique_labels:
        # Get indices for this label
        indices = [i for i, lbl in enumerate(labels) if lbl == label]
        random.shuffle(indices)
        
        # Calculate split points
        train_end = int(split_ratios[0] * len(indices))
        val_end = train_end + int(split_ratios[1] * len(indices))
        
        # Split by indices
        train_indices = indices[:train_end]
        val_indices = indices[train_end:val_end]
        test_indices = indices[val_end:]
        
        # Add to splits
        splits['train'].extend([images[i] for i in train_indices])
        splits['val'].extend([images[i] for i in val_indices])
        splits['test'].extend([images[i] for i in test_indices])
    
    return splits

def visualize_split_distribution(source_dir, splits):
    categories = os.listdir(source_dir)
    categories = [c for c in categories if os.path.isdir(os.path.join(source_dir, c))]
    
    # Count files in each category for each split
    counts = {}
    for split_name, files in splits.items():
        counts[split_name] = Counter()
        for file in files:
            category = next(cat for cat in categories if file.get('category') == cat)
            counts[split_name][category] += 1
    
    # Create plot
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(categories))
    width = 0.25
    
    # Plot bars for each split
    ax.bar(x - width, [counts['train'][cat] for cat in categories], width, label='Train')
    ax.bar(x, [counts['val'][cat] for cat in categories], width, label='Validation')
    ax.bar(x + width, [counts['test'][cat] for cat in categories], width, label='Test')
    
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylabel('Number of Images')
    ax.set_title('Class Distribution Across Splits')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig('split_distribution.png')
    plt.close()

def split_dataset(source_dir, dest_dir, split_ratios=(0.7, 0.15, 0.15)):
    assert sum(split_ratios) == 1.0, "Split ratios must sum to 1.0"
    
    # Get all categories
    categories = [c for c in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, c))]
    print(f"Found categories: {categories}")
    
    # Collect all images and their labels
    all_images = []
    all_labels = []
    
    for category in categories:
        category_path = os.path.join(source_dir, category)
        image_files = [f for f in os.listdir(category_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        for img_file in image_files:
            all_images.append({'path': os.path.join(category_path, img_file), 
                              'filename': img_file, 
                              'category': category})
            all_labels.append(category)
    
    # Create stratified splits
    splits = stratified_split(all_images, all_labels, split_ratios)
    
    # Create directories and copy files
    for split_name, files in splits.items():
        print(f"Creating {split_name} split with {len(files)} files")
        
        for file_info in files:
            category = file_info['category']
            split_category_dir = os.path.join(dest_dir, split_name, category)
            os.makedirs(split_category_dir, exist_ok=True)
            
            src_path = file_info['path']
            dst_path = os.path.join(split_category_dir, file_info['filename'])
            shutil.copy2(src_path, dst_path)
    
    # Print summary
    for split_name, files in splits.items():
        category_counts = Counter(file_info['category'] for file_info in files)
        print(f"{split_name.capitalize()} set: {len(files)} total files")
        for category, count in category_counts.items():
            print(f"  - {category}: {count} files")
    
    # Visualize distribution
    visualize_split_distribution(source_dir, splits)

if __name__ == "__main__":
    src_dir = os.path.join(os.path.dirname(__file__), 'preprocessed_data')
    dst_dir = os.path.join(os.path.dirname(__file__), 'preprocessed_data_split')
    split_dataset(src_dir, dst_dir)