import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import torch
import torch.nn as nn
import cv2
import numpy as np
from PIL import Image, ImageTk
import sys
import glob

# Import the model class from CNN_model.py
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from CNN_model import BrainTumorCNN, get_model

# Import preprocessing functions from preprocess.py
from preprocess import crop_brain_mri, resize_image, apply_clahe

class BrainTumorDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Brain Tumor Detection")
        self.root.geometry("800x600")
        self.root.configure(bg="#f0f0f0")
        
        # Set class names
        self.class_names = ['No Tumor', 'Tumor']
        
        # Initialize model variables
        self.model = None
        self.model_type = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Create UI elements
        self.create_widgets()
        
        # Populate models dropdown
        self.load_available_models()

    def create_widgets(self):
        # Main frame
        main_frame = tk.Frame(self.root, bg="#f0f0f0")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Title
        title_label = tk.Label(main_frame, text="Brain Tumor Detection System", 
                              font=("Arial", 18, "bold"), bg="#f0f0f0")
        title_label.pack(pady=(0, 20))
        
        # Control frame (left side)
        control_frame = tk.Frame(main_frame, bg="#f0f0f0", width=300)
        control_frame.pack(side=tk.LEFT, fill=tk.BOTH, padx=(0, 10))
        
        # Model selection
        model_frame = tk.LabelFrame(control_frame, text="Model Selection", bg="#f0f0f0", padx=10, pady=10)
        model_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.model_var = tk.StringVar()
        self.model_dropdown = ttk.Combobox(model_frame, textvariable=self.model_var, state="readonly", width=30)
        self.model_dropdown.pack(fill=tk.X, pady=5)
        self.model_dropdown.bind("<<ComboboxSelected>>", self.load_selected_model)
        
        # Image selection
        image_frame = tk.LabelFrame(control_frame, text="Image Selection", bg="#f0f0f0", padx=10, pady=10)
        image_frame.pack(fill=tk.X, pady=(0, 10))
        
        browse_button = tk.Button(image_frame, text="Browse Image", command=self.browse_image, 
                                 bg="#4CAF50", fg="white", padx=10, pady=5)
        browse_button.pack(fill=tk.X, pady=5)
        
        # Prediction
        predict_frame = tk.LabelFrame(control_frame, text="Prediction", bg="#f0f0f0", padx=10, pady=10)
        predict_frame.pack(fill=tk.X, pady=(0, 10))
        
        predict_button = tk.Button(predict_frame, text="Predict", command=self.predict, 
                                  bg="#2196F3", fg="white", padx=10, pady=5)
        predict_button.pack(fill=tk.X, pady=5)
        
        self.result_label = tk.Label(predict_frame, text="Result: -", bg="#f0f0f0", font=("Arial", 12))
        self.result_label.pack(pady=5)
        
        self.confidence_label = tk.Label(predict_frame, text="Confidence: -", bg="#f0f0f0", font=("Arial", 12))
        self.confidence_label.pack(pady=5)
        
        # Status
        self.status_var = tk.StringVar()
        self.status_var.set("Status: Ready")
        status_label = tk.Label(control_frame, textvariable=self.status_var, bg="#f0f0f0", 
                              bd=1, relief=tk.SUNKEN, anchor=tk.W)
        status_label.pack(fill=tk.X, side=tk.BOTTOM, pady=(10, 0))
        
        # Image display frame (right side)
        self.display_frame = tk.LabelFrame(main_frame, text="Image Preview", bg="#f0f0f0", width=400)
        self.display_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        self.canvas = tk.Canvas(self.display_frame, bg="#ffffff")
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # image placeholder
        self.image_path = None
        self.display_image = None
        self.processed_tensor = None

    def load_available_models(self):
        self.status_var.set("Status: Searching for models...")
        
        # Find model directory
        current_dir = os.path.dirname(os.path.abspath(__file__))
        models_dir = os.path.join(current_dir, 'models')
        
        if not os.path.exists(models_dir):
            messagebox.showerror("Error", f"Models directory not found: {models_dir}")
            self.status_var.set("Status: No models directory found")
            return
            
        # Find all model files
        model_files = glob.glob(os.path.join(models_dir, "*.pth"))
        
        if not model_files:
            messagebox.showwarning("Warning", "No model files found in the models directory")
            self.status_var.set("Status: No model files found")
            return
            
        # Extract model names for dropdown
        model_names = [os.path.basename(f) for f in model_files]
        self.model_dropdown['values'] = model_names
        
        self.status_var.set(f"Status: Found {len(model_names)} models")

    def load_selected_model(self, event=None):
        """Load the selected model"""
        if not self.model_var.get():
            return
            
        self.status_var.set("Status: Loading model...")
        
        try:
            # Get model path
            model_filename = self.model_var.get()
            current_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(current_dir, 'models', model_filename)
            
            # Determine model type from filename
            if 'custom' in model_filename.lower():
                self.model_type = 'custom'
            elif 'resnet' in model_filename.lower():
                self.model_type = 'resnet18'
            elif 'efficient' in model_filename.lower():
                self.model_type = 'efficientnet'
            elif 'dense' in model_filename.lower():
                self.model_type = 'densenet'
            else:
                # Default to custom
                self.model_type = 'custom'
            
            # Create model
            self.model = get_model(self.model_type, num_classes=2)
            
            # Load weights
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.to(self.device)
            self.model.eval()
            
            self.status_var.set(f"Status: Model '{model_filename}' loaded successfully")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model: {str(e)}")
            self.status_var.set("Status: Error loading model")
            self.model = None

    def browse_image(self):
        filetypes = [
            ("Image files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
            ("All files", "*.*")
        ]
        
        filepath = filedialog.askopenfilename(
            title="Select Brain MRI Image",
            filetypes=filetypes
        )
        
        if filepath:
            self.image_path = filepath
            self.load_and_display_image(filepath)
            self.status_var.set(f"Status: Image loaded: {os.path.basename(filepath)}")
            # Reset prediction
            self.result_label.config(text="Result: -")
            self.confidence_label.config(text="Confidence: -")

    def load_and_display_image(self, filepath):
        try:
            # Load and preprocess image
            self.processed_tensor, preview_img = self.preprocess_image(filepath)
            
            # Convert to PhotoImage for display
            preview_img = cv2.cvtColor(preview_img, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(preview_img)
            
            # Resize for display if needed
            canvas_width = self.canvas.winfo_width()
            canvas_height = self.canvas.winfo_height()
            
            if canvas_width > 10 and canvas_height > 10:  # Make sure canvas has been drawn
                # Calculate resize ratio
                img_width, img_height = pil_img.size
                ratio = min(canvas_width/img_width, canvas_height/img_height)
                new_size = (int(img_width*ratio), int(img_height*ratio))
                pil_img = pil_img.resize(new_size, Image.LANCZOS)
            
            # Create PhotoImage and keep reference
            self.display_image = ImageTk.PhotoImage(pil_img)
            
            # Clear canvas and display new image
            self.canvas.delete("all")
            self.canvas.create_image(
                self.canvas.winfo_width()/2, 
                self.canvas.winfo_height()/2,
                image=self.display_image, anchor=tk.CENTER
            )
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load image: {str(e)}")
            self.status_var.set("Status: Error loading image")

    def preprocess_image(self, image_path):
        # Read image
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not read image: {image_path}")
            
        # Apply preprocessing steps
        cropped = crop_brain_mri(img, padding=10)
        resized = resize_image(cropped, target_size=(230, 230))
        
        # Create a grayscale version for CLAHE
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        enhanced = apply_clahe(gray)
        
        # For display
        preview_img = enhanced.copy()
        
        # Convert to tensor for model
        normalized = enhanced.astype(np.float32) / 255.0
        
        # Convert from HWC to NCHW format
        tensor = torch.from_numpy(normalized).permute(2, 0, 1).unsqueeze(0)
        
        return tensor, preview_img

    def predict(self):
        if self.model is None:
            messagebox.showwarning("Warning", "Please select and load a model first")
            return
            
        if self.image_path is None or self.processed_tensor is None:
            messagebox.showwarning("Warning", "Please select an image first")
            return
            
        self.status_var.set("Status: Making prediction...")
        
        try:
            # Make prediction
            with torch.no_grad():
                self.processed_tensor = self.processed_tensor.to(self.device)
                outputs = self.model(self.processed_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
                prediction = torch.argmax(probabilities).item()
                confidence = probabilities[prediction].item() * 100
            
            # Update results
            result_text = self.class_names[prediction]
            self.result_label.config(
                text=f"Result: {result_text}", 
                fg="red" if prediction == 1 else "green"
            )
            self.confidence_label.config(text=f"Confidence: {confidence:.2f}%")
            
            self.status_var.set(f"Status: Prediction complete - {result_text}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Prediction failed: {str(e)}")
            self.status_var.set("Status: Error during prediction")

def main():
    root = tk.Tk()
    app = BrainTumorDetectionApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()