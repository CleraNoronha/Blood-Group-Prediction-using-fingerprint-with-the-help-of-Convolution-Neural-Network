from PIL import Image
import cv2
import numpy as np

# Load MFS100 image
img = Image.open("FingerImage.bmp")

# Step 1: Resize to dataset size (96x103)
img_resized = img.resize((96, 103))

# Step 2: Convert to grayscale (L mode)
img_gray = img_resized.convert("L")

# Step 3: Convert to NumPy array and normalize
img_array = np.array(img_gray) / 255.0  

# Step 4: Expand dimensions for CNN (batch_size, height, width, channels)
img_ready = np.expand_dims(img_array, axis=-1)   # add channel
img_ready = np.expand_dims(img_ready, axis=0)    # add batch dimension

# Now 'img_ready' can be fed into your CNN model
print("Processed image shape:", img_ready.shape)

# Optional: Save converted image (to look like dataset image)
img_gray.save("FingerImage_converted.bmp")
