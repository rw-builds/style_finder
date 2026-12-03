# models/image_processor.py
"""
Module for image processing, encoding, and similarity matching.
This module handles the conversion of images to vectors and finding
similar images in the dataset.
"""

import torch
import torchvision.transforms as transforms
from torchvision.models import resnet50
from PIL import Image
import requests
import base64
from io import BytesIO
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class ImageProcessor:
    """
    Handles image processing, encoding, and similarity comparisons.
    """
    
    def __init__(self, image_size=(224, 224), 
                 norm_mean=[0.485, 0.456, 0.406], 
                 norm_std=[0.229, 0.224, 0.225]):
        """
        Initialize the image processor with a pre-trained ResNet50 model.
        
        Args:
            image_size (tuple): Target size for input images
            norm_mean (list): Normalization mean values for RGB channels
            norm_std (list): Normalization standard deviation values for RGB channels
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.model = resnet50(pretrained=True).to(self.device)
        
        self.preprocess = transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),  # Converts the image to a PyTorch tensor (channels × height × width) and scales pixel values to [0, 1].
            transforms.Normalize(mean=norm_mean, std=norm_std),  # Standardizes each RGB channel using (value - mean) / std, matching the input format expected by the pretrained ResNet50.
        ])

    def encode_image(self, image_input, is_url=True):
        """
        Encode an image and extract its feature vector.
        
        Args:
            image_input: URL or local path to the image
            is_url: Whether the input is a URL (True) or a local file path (False)
            
        Returns:
            dict: Contains 'base64' string and 'vector' (feature embedding)
        """
        try:
            if is_url:
                # Fetch from URL
                response = requests.get(image_input)
                response.raise_for_status()  # Raises an HTTPError if the request returned an unsuccessful status code.
                image = Image.open(BytesIO(response.content)).convert("RGB")
            else:
                # Load the image from a local file
                image = Image.open(image_input).convert("RGB")
            
            # Convert image a jpeg then to base64
            buffered = BytesIO()
            image.save(buffered, format="JPEG")
            base64_string = base64.b64encode(buffered.getvalue()).decode("utf-8")
            
            # Preprocess the image for ResNet50
            # for batch processing use input_tensor = torch.stack([self.preprocess(image) for image in images]).to(self.device)
            # or could use input_tensor = torch.stack([self.preprocess(image)]).to(self.device) for 1 image
            input_tensor = self.preprocess(image).unsqueeze(0).to(self.device)
            
            # Extract features using ResNet50 and convert to numpy array
            # Hint: Use torch.no_grad() to disable gradient calculation
            with torch.no_grad(): # Disables gradient tracking during feature extraction, saving memory and computation (gradients are needed when training a model)
                features = self.model(input_tensor)
            
            # without no_grad, need to detach the tensor first or numpy will error
            # feature_vector = features.detach().cpu().numpy().flatten()
            feature_vector =features.cpu().numpy().flatten()
            
            return {"base64": base64_string, "vector": feature_vector}
        except Exception as e:
            print(f"Error encoding image: {e}")
            return {"base64": None, "vector": None}

    def find_closest_match(self, user_vector, dataset):
        """
        Find the closest match in the dataset based on cosine similarity.
        
        Args:
            user_vector: Feature vector of the user-uploaded image
            dataset: DataFrame containing precomputed feature vectors
            
        Returns:
            tuple: (Closest matching row, similarity score)
        """
        try:
            # TODO: Extract all embedding vectors from the dataset
            # Hint: Use np.vstack on the 'Embedding' column
            dataset_vectors = None  # YOUR CODE HERE
            
            # TODO: Calculate cosine similarity between user vector and all dataset vectors
            # Hint: Use cosine_similarity from sklearn and reshape user_vector to (1, -1)
            similarities = None  # YOUR CODE HERE
            
            # TODO: Find the index of the most similar vector and its similarity score
            # Hint: Use np.argmax to find the index with the highest similarity
            closest_index = None  # YOUR CODE HERE
            similarity_score = None  # YOUR CODE HERE
            
            # Retrieve the closest matching row
            closest_row = dataset.iloc[closest_index]
            return closest_row, similarity_score
        except Exception as e:
            print(f"Error finding closest match: {e}")
            return None, None