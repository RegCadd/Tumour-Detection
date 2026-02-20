import cv2
import numpy as np
import os
from sklearn.utils import shuffle
from tqdm import tqdm
import matplotlib.pyplot as plt

def crop_brain_mri(image, padding=10):
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # noise removal with bilateral filter (preserves edges better)
    filtered = cv2.bilateralFilter(gray, 5, 75, 75)
    
    # thresholding with OTSU
    _, thresh = cv2.threshold(filtered, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        print("No contours found - using original image")
        cropped = image
    else:
        # Get largest contour (brain)
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Create a mask and fill the largest contour
        mask = np.zeros_like(gray)
        cv2.drawContours(mask, [largest_contour], 0, 255, -1)
        
        # Get bounding rectangle with padding
        x, y, w, h = cv2.boundingRect(largest_contour)
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(image.shape[1] - x, w + 2 * padding)
        h = min(image.shape[0] - y, h + 2 * padding)
        
        # Crop the image
        if len(image.shape) == 3:
            cropped = image[y:y+h, x:x+w]
        else:
            cropped = image[y:y+h, x:x+w]
            cropped = cv2.cvtColor(cropped, cv2.COLOR_GRAY2BGR)

    # Ensure we're always returning a 3-channel image
    if len(cropped.shape) == 2:
        cropped = cv2.cvtColor(cropped, cv2.COLOR_GRAY2BGR)

    return cropped

def resize_image(image, target_size=(230, 230)):
    # Calculate aspect ratio
    h, w = image.shape[:2]
    aspect = w / h
    
    # Create a black canvas of the target size
    canvas = np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
    
    # Calculate new dimensions preserving aspect ratio
    if aspect > 1:  # Width > Height
        new_w = target_size[0]
        new_h = int(new_w / aspect)
    else:  # Height >= Width
        new_h = target_size[1]
        new_w = int(new_h * aspect)
    
    # Resize the image
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # Calculate position to paste the resized image
    x_offset = (target_size[0] - new_w) // 2
    y_offset = (target_size[1] - new_h) // 2
    
    # Paste the resized image onto the canvas
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    
    return canvas

def apply_clahe(image):
    # Check if image is already grayscale
        # Apply CLAHE directly to grayscale image
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(image)
        
    # Convert back to 3-channel 
    enhanced_bgr = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    
    return enhanced_bgr

def save_preprocessed_image(image, save_dir, filename):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, filename)
    
    # Convert normalized image (0-1) back to 0-255 for saving 
    if image.dtype == np.float32 or image.dtype == np.float64:
        if np.max(image) <= 1.0:
            image_to_save = (image * 255).astype(np.uint8)
        else:
            image_to_save = image.astype(np.uint8)
    else:
        image_to_save = image
    
    cv2.imwrite(path, image_to_save)

def visualize_preprocessing(original, cropped, resized, enhanced, save_path=None):
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    
    axes[0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    axes[0].set_title('Original')
    axes[0].axis('off')
    
    axes[1].imshow(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))
    axes[1].set_title('Cropped')
    axes[1].axis('off')
    
    axes[2].imshow(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
    axes[2].set_title('Resized')
    axes[2].axis('off')
    
    axes[3].imshow(cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB))
    axes[3].set_title('Enhanced')
    axes[3].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()

def load_dataset(dataset_path, save_preprocessed=False, save_base_dir=None, visualize=False):
    if save_base_dir is None:
        save_base_dir = os.path.join(os.path.dirname(__file__), 'preprocessed_data')
    
    X = []
    y = []
    
    # Visualization directory
    if visualize:
        vis_dir = os.path.join(save_base_dir, 'visualizations')
        os.makedirs(vis_dir, exist_ok=True)

    classes = {'augmented_datayes': 1, 'augmented_datano': 0}
    
    for label_name, label_value in classes.items():
        class_dir = os.path.join(dataset_path, label_name)
        if not os.path.isdir(class_dir):
            raise FileNotFoundError(f"Missing directory: {class_dir}")
        
        files = [f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        print(f"Processing {len(files)} images from {label_name}")
        
        for filename in tqdm(files, desc=f"Processing {label_name}"):
            file_path = os.path.join(class_dir, filename)
            img = cv2.imread(file_path)
            
            if img is None:
                print(f"Skipping unreadable image: {file_path}")
                continue

            # Apply preprocessing pipeline
            cropped = crop_brain_mri(img, padding=10)
            resized = resize_image(cropped)
            enhanced = apply_clahe(resized) 
            normalized = enhanced / 255.0
            
            # Visualize preprocessing steps for a sample of images
            if visualize and np.random.random() < 0.05:  # 5% of images
                vis_path = os.path.join(vis_dir, f"{label_name}_{filename}_vis.png")
                visualize_preprocessing(img, cropped, resized, enhanced, vis_path)

            # Optional saving
            if save_preprocessed:
                class_save_dir = os.path.join(save_base_dir, label_name)
                save_preprocessed_image(enhanced, class_save_dir, filename)
            
            X.append(normalized)
            y.append(label_value)
    
    # Convert to numpy arrays
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    
    # Shuffle data
    X, y = shuffle(X, y, random_state=42)
    
    print(f"Dataset loaded: {X.shape[0]} images, Classes: {np.bincount(y)}")
    
    return X, y

if __name__ == "__main__":
    base_path = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(base_path, 'brain_tumor_dataset')
    X, y = load_dataset(
        dataset_path=dataset_path,
        save_preprocessed=True,
        visualize=False
    )