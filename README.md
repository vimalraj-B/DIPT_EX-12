# Experiment 12: Face Detection with Haar Cascades
### Developed By : VIMALRAJ B
### Register Number : 212224230304
### Aim:

To perform image processing operations such as ROI segmentation using Bitwise AND, handwriting detection using edge detection and contour analysis, and object detection with labels using the MobileNet-SSD model.

### Procedure:
1. Import the required libraries such as OpenCV, NumPy and Matplotlib.
2. Read the input image using cv2.imread().
3. ROI Segmentation: Define the Region of Interest (ROI), create a mask and apply the Bitwise AND operation to extract the selected region.
4. Handwriting Detection: Convert the image into grayscale and apply Gaussian Blur to reduce noise.
5. Apply Canny Edge Detection to identify edges in the handwriting image.
6. Find contours and filter them based on area. Draw bounding boxes around the detected handwriting regions.
7. Object Detection: Load the MobileNet-SSD pre-trained model and define the class labels.
8. Read the input image and convert it into a blob using cv2.dnn.blobFromImage().
9. Set the input to the model and perform object detection using net.forward().
10. Apply a confidence threshold of 0.5, identify object labels and draw bounding boxes around detected objects.
11. Display the final output image using Matplotlib.


### Program :
### STEP 1 : ROI Segmentation in an image using Bitwise AND :

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt
# Step 1: Read the image and convert the image into RGB
image = cv2.imread(r"C:\Users\ADMIN\Downloads\vimal.jpeg")  # Replace with your image path
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
# Step 2: Display the original image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('on')
plt.show()
# Step 4: Set the pixels to display the ROI (Region of Interest)
# Define the coordinates for the Region of Interest (ROI)
# (startY:endY, startX:endX)
roi = image[100:420, 200:550]  # ROI coordinates (adjust as needed)

# Create a blank mask of the same size as the original image
mask = np.zeros_like(image)
# Place the ROI on the mask
mask[100:420, 200:550] = roi
# Step 5: Perform bitwise conjunction of the two arrays using bitwise_and
segmented_roi = cv2.bitwise_and(image, mask)
# Step 6: Display the segmented ROI from the image
segmented_roi_rgb = cv2.cvtColor(segmented_roi, cv2.COLOR_BGR2RGB)
plt.imshow(segmented_roi_rgb)
plt.title("Segmented ROI")
plt.axis('on')
plt.show()

```

### STEP 2 : Handwriting Detection in an image :
```python
import cv2
import numpy as np
import matplotlib.pyplot as plt
# Step 1: Read the image and convert it to RGB for displaying
image = cv2.imread(r"C:\Users\ADMIN\Downloads\WhatsApp Image 2026-12-02 at 6.38.19 PM.jpeg")  # Replace with your actual image file path
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
# Original Image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')
# Step 2: Convert the image to grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # Convert to grayscale

# Step 3: Apply Gaussian blur to reduce noise
blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)  # Apply Gaussian blur (5x5 kernel)
# Step 5: Use Canny edge detector to find edges
edges = cv2.Canny(blurred_image, 50, 150)  # Detect edges using Canny (thresholds 50 and 150)
# Canny Edge Detection
plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')
# Step 6: Find contours in the edged image
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
# Step 7: Filter contours based on area and draw bounding boxes
result_image = image.copy()  # Create a copy of the original image to draw bounding boxes
for contour in contours:
    if cv2.contourArea(contour) > 50:  # Filter out small areas
        x, y, w, h = cv2.boundingRect(contour)  # Get the bounding box for the contour
        cv2.rectangle(result_image, (x, y), (x + w, y + h), (0, 255, 0), 2)  # Draw the rectangle
# Handwriting Detection Result
plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
plt.title("Handwriting Detection")
plt.axis('off')
```

### STEP 3 : Object detection with labels in an image using MobileNet-SSD :
```python
import cv2
import os
import numpy as np
import matplotlib.pyplot as plt
config_file = r"C:\Users\ADMIN\Downloads\deploy.prototxt"
weights = r"C:\Users\ADMIN\Downloads\mobilenet_iter_73000.caffemodel"

# Load the MobileNet model
net = cv2.dnn.readNetFromCaffe(config_file, weights)

# Step 4: Create a class label and print the same
class_labels = {0: 'background', 1: 'aeroplane', 2: 'bicycle', 3: 'bird', 4: 'boat',
                5: 'bottle', 6: 'bus', 7: 'car', 8: 'cat', 9: 'chair', 10: 'cow', 11: 'diningtable',
                12: 'dog', 13: 'horse', 14: 'motorbike', 15: 'person', 16: 'pottedplant', 17: 'sheep',
                18: 'sofa', 19: 'train', 20: 'tvmonitor',21:'flagpost'}
# Step 5: Read the image
image = cv2.imread(r"C:\Users\ADMIN\Downloads\1111x.jpeg")  # Replace with your image path
(h, w) = image.shape[:2]
# Convert image to RGB for displaying with Matplotlib
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
# Create a blob for DNN processing
blob = cv2.dnn.blobFromImage(image, 0.007843, (300, 300), 127.5)
# Step 6: Set the model and threshold to 0.5
net.setInput(blob)
detections = net.forward()
# Step 7: Flatten the index, confidence
for i in range(detections.shape[2]):
    confidence = detections[0, 0, i, 2]

    if confidence > 0.5:  # Confidence threshold
        index = int(detections[0, 0, i, 1])  # Get class index
        label = class_labels[index]  # Get label name
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (startX, startY, endX, endY) = box.astype("int")
# Step 8: Draw rectangles and labels on the image
        cv2.rectangle(image_rgb, (startX, startY), (endX, endY), (0, 255, 0), 2)
        cv2.putText(image_rgb, label, (startX, startY - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
# Step 9: Display the image using Matplotlib
plt.imshow(image_rgb)
plt.title("Object Detection with MobileNet-SSD")
plt.axis("off")
plt.show()
```
### Output :

### STEP 1 : ROI Segmentation in an image using Bitwise AND :
<img width="352" height="434" alt="82fb5407-6104-4946-a742-969092cd76d4" src="https://github.com/user-attachments/assets/9fe762b7-87ba-4741-a65b-b56fde72e64b" /></br>


<img width="352" height="434" alt="45a08970-1d1d-474d-a48d-2061ec9f6acb" src="https://github.com/user-attachments/assets/d36c4898-1b19-4720-8b06-8b1589f08420" />

### STEP 2 : Handwriting Detection in an image :

<img width="389" height="410" alt="bba5bb0b-f493-4005-b3a1-81e6dfd3876c" src="https://github.com/user-attachments/assets/20b2655e-4b37-4efa-a922-1f70d8f2f553" /></br>

<img width="389" height="410" alt="86d7e752-26b7-4c1c-a721-660358d7ef91" src="https://github.com/user-attachments/assets/192ec84f-1189-4249-aa99-59c5b33e1be5" /></br>

<img width="389" height="410" alt="85ad9934-6430-4165-b553-df2e42774e18" src="https://github.com/user-attachments/assets/e6520e75-eb2e-4345-b3e4-0fecae5855a3" />


### STEP 3 : Object detection with labels in an image using MobileNet-SSD :

<img width="347" height="410" alt="6adc89e0-d208-4a6b-bf69-7c1d4f3bc0f4" src="https://github.com/user-attachments/assets/9a433b16-53c9-4751-a636-802c16d04f20" />


### Result:

Thus, ROI segmentation, handwriting detection and object detection using the MobileNet-SSD model were successfully performed using OpenCV, and the detected regions and objects were displayed with appropriate bounding boxes and labels.
