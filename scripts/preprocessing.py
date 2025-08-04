
import cv2
import os
import numpy as np

class SafetyHatDataProcessor:
  def __init__(self, target_size=(224, 224)):
    self.target_size = target_size
    self.class_mapping = {'Hardhat': 0, 'NO-Hardhat': 1}

  def preprocess_image(self, image_bytes):
    """Extract cropped objects based on CSV annotations"""


    cropped_image = ""
    failed_crops = 0


    np_arr = np.frombuffer(image_bytes, np.uint8)
    
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    
      

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize to target size
    img = cv2.resize(img, self.target_size)

    # Normalize pixel values
    img = img.astype(np.float32) / 255.0


    img = np.expand_dims(img, axis=0)
    print(f"Successfully processed objects")

  
    return img

