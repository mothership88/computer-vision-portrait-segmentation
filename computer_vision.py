
# =================================================================================================
#
# PROJECT: COMPUTER VISION – PORTRAIT SEGMENTATION & SPACE BACKGROUND REPLACEMENT
#
# =================================================================================================
#
# ENVIRONMENT:
# Select Interpreter -> CTRL + SHIFT + P
# Choose:
# GITHUB COMPUTER VISION\.venv\Scripts\python.exe
#
# INSTALLATION (execute in VS Code terminal, not in this Python file):
#
# python -m pip install numpy matplotlib scikit-image pillow "rembg[cpu]"
#
# =================================================================================================
# PROJECT ROADMAP
#
# STEP 1 - IMAGE LOADING & ANALYSIS
# STEP 2 - COLOR SPACE CONVERSION: RGB, GRAYSCALE, HSV, LAB
# STEP 3 - IMAGE FILTERING & EDGE DETECTION: GAUSSIAN, MEDIAN, SOBEL, CANNY
# STEP 4 - FOREGROUND SEGMENTATION: BACKGROUND REMOVAL
# STEP 5 - MASK REFINEMENT
# STEP 6 - BACKGROUND REPLACEMENT & COMPOSITING
#
# =================================================================================================


# =================================================================================================
# IMPORT LIBRARIES
# =================================================================================================

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from rembg import remove, new_session

from skimage import io, color, filters, feature, util
from skimage.filters import median
from skimage.morphology import disk


print("Python interpreter:", sys.executable)


# =================================================================================================
# PROJECT PATHS
# =================================================================================================

BASE_DIR = Path(__file__).resolve().parent

# INPUT IMAGES
input_path = BASE_DIR / "PHOTO_1.png"
background_path = BASE_DIR / "BACKGROUND.jpeg"

# OUTPUT IMAGES
output_path = BASE_DIR / "portrait_no_background.png"
refined_path = BASE_DIR / "portrait_refined.png"
output_path2 = BASE_DIR / "final_portrait_galaxy.png"


# Check if input files exist

if not input_path.exists():
    raise FileNotFoundError(f"Portrait not found: {input_path}")

if not background_path.exists():
    raise FileNotFoundError(f"Background not found: {background_path}")


print("Portrait found:", input_path)
print("Background found:", background_path)



print("Image saved without original metadata.")
# =================================================================================================
# STEP 1 - IMAGE LOADING & ANALYSIS
# =================================================================================================

print("\n========== STEP 1: IMAGE ANALYSIS ==========")

# Load original portrait
image = io.imread(input_path)

# If image has an Alpha channel, convert it to RGB
if image.ndim == 3 and image.shape[-1] == 4:
    image = color.rgba2rgb(image)

# Check image properties

print("Image successfully loaded!")
print("Image shape:", image.shape)
print("Image dimensions:", image.ndim)
print("Data type:", image.dtype)
print("Total elements:", image.size)
print("Number of channels:", image.shape[-1])


# Display original image

plt.figure(figsize=(6, 6))
plt.imshow(image)
plt.title("Original Portrait")
plt.axis("off")
plt.show()


# Extract RGB channels

red_channel = image[:, :, 0]
green_channel = image[:, :, 1]
blue_channel = image[:, :, 2]

print("Red channel shape:", red_channel.shape)
print("Green channel shape:", green_channel.shape)
print("Blue channel shape:", blue_channel.shape)


# Display RGB channels

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(red_channel, cmap="Reds")
axes[0].set_title("Red Channel")

axes[1].imshow(green_channel, cmap="Greens")
axes[1].set_title("Green Channel")

axes[2].imshow(blue_channel, cmap="Blues")
axes[2].set_title("Blue Channel")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()


# Select one pixel

if image.shape[0] > 200 and image.shape[1] > 200:
    pixel = image[200, 200]
    print("RGB pixel:", pixel)


# Convert image to float

image_float = util.img_as_float(image)

print("Original dtype:", image.dtype)
print("New dtype:", image_float.dtype)

print("Original min:", image.min())
print("Original max:", image.max())

print("Float min:", image_float.min())
print("Float max:", image_float.max())


# Statistical analysis

print("Mean pixel value:", np.mean(image))
print("Standard deviation:", np.std(image))
print("Minimum pixel value:", np.min(image))
print("Maximum pixel value:", np.max(image))

print("Mean Red:", np.mean(red_channel))
print("Mean Green:", np.mean(green_channel))
print("Mean Blue:", np.mean(blue_channel))


# =================================================================================================
# STEP 2 - COLOR SPACE CONVERSION
# =================================================================================================

print("\n========== STEP 2: COLOR SPACES ==========")

# RGB to Grayscale

gray = color.rgb2gray(image)

# RGB to HSV

hsv = color.rgb2hsv(image)

# RGB to LAB

lab = color.rgb2lab(image)


# Display color spaces

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

axes[0, 0].imshow(image)
axes[0, 0].set_title("Original RGB")

axes[0, 1].imshow(gray, cmap="gray")
axes[0, 1].set_title("Grayscale")

axes[1, 0].imshow(hsv)
axes[1, 0].set_title("HSV")

axes[1, 1].imshow(lab)
axes[1, 1].set_title("LAB")

for ax in axes.ravel():
    ax.axis("off")

plt.tight_layout()
plt.show()


# Analyze dimensions

print("RGB shape:", image.shape)
print("Grayscale shape:", gray.shape)
print("HSV shape:", hsv.shape)
print("LAB shape:", lab.shape)

print("HSV min/max:", hsv.min(), hsv.max())
print("LAB min/max:", lab.min(), lab.max())


# =================================================================================================
# STEP 3 - IMAGE FILTERING & EDGE DETECTION
# =================================================================================================

print("\n========== STEP 3: IMAGE FILTERING ==========")

# Gaussian filter

gaussian = filters.gaussian(gray, sigma=1)

# Median filter

median_filtered = median(
    (gray * 255).astype(np.uint8),
    footprint=disk(3)
)

# Sobel edge detection

sobel_edges = filters.sobel(gray)

# Canny edge detection

canny_edges = feature.canny(
    gray,
    sigma=1.5
)


# Display results

fig, axes = plt.subplots(2, 3, figsize=(15, 10))

images = [
    image,
    gray,
    gaussian,
    median_filtered,
    sobel_edges,
    canny_edges
]

titles = [
    "Original Image",
    "Grayscale",
    "Gaussian Filter",
    "Median Filter",
    "Sobel Edges",
    "Canny Edges"
]

for ax, img, title in zip(axes.ravel(), images, titles):
    ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.show()


# Analyze filtering results

print("Original shape:", image.shape)
print("Grayscale shape:", gray.shape)

print("Gaussian min/max:", gaussian.min(), gaussian.max())
print("Sobel min/max:", sobel_edges.min(), sobel_edges.max())

print("Canny detected pixels:", np.sum(canny_edges))
print("Canny edge percentage:", np.mean(canny_edges) * 100)


# =================================================================================================
# STEP 4 - FOREGROUND SEGMENTATION
# BACKGROUND REMOVAL USING REMBG + LIGHTWEIGHT U2NETP MODEL
# =================================================================================================

print("\n========== STEP 4: FOREGROUND SEGMENTATION ==========")

# Load original portrait using Pillow

portrait = Image.open(input_path).convert("RGB")

print("Original image size:", portrait.size)
print("Original image mode:", portrait.mode)


# Resize image to reduce memory consumption
# Aspect ratio is preserved

portrait.thumbnail((1024, 1024))

print("Resized image size:", portrait.size)


# Create lightweight AI segmentation model

session = new_session("u2netp")


# Remove background

output = remove(
    portrait,
    session=session
)


# Save transparent jpeg

output.save(output_path)

print("Background removed successfully!")
print("Output saved to:", output_path)


# =================================================================================================
# STEP 4.1 - ALPHA CHANNEL ANALYSIS
# =================================================================================================

result = np.array(output)

print("Result shape:", result.shape)
print("Result dimensions:", result.ndim)
print("Result data type:", result.dtype)


# Extract Alpha channel

alpha = result[:, :, 3]

print("Alpha minimum:", alpha.min())
print("Alpha maximum:", alpha.max())
print("Alpha mean:", alpha.mean())


# Calculate percentage of fully transparent pixels

transparent_pixels = np.sum(alpha == 0)
total_pixels = alpha.size

percentage = transparent_pixels / total_pixels * 100

print("Transparent pixels:", percentage, "%")


# =================================================================================================
# STEP 4.2 - VISUALIZATION
# =================================================================================================

fig, axes = plt.subplots(1, 3, figsize=(15, 6))

axes[0].imshow(portrait)
axes[0].set_title("Original Portrait")

axes[1].imshow(alpha, cmap="gray")
axes[1].set_title("Alpha Mask")

axes[2].imshow(output)
axes[2].set_title("Foreground Segmentation")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()

print("\n========== STEP 4 COMPLETED ==========")


# =================================================================================================
# STEP 5 - MASK REFINEMENT
# =================================================================================================

print("\n========== STEP 5: MASK REFINEMENT ==========")


# Convert segmented image to NumPy array

result = np.array(output)


# Extract Alpha channel

alpha = result[:, :, 3]


# Normalize Alpha between 0 and 1

alpha_float = alpha.astype(np.float32) / 255.0


# Apply light Gaussian smoothing

alpha_smooth = filters.gaussian(
    alpha_float,
    sigma=1
)


# Convert Alpha back to uint8 (0-255)

alpha_refined = (alpha_smooth * 255).astype(np.uint8)


# Copy segmented image

refined_result = result.copy()


# Replace original Alpha channel with refined Alpha

refined_result[:, :, 3] = alpha_refined


# Create RGBA image

refined_image = Image.fromarray(refined_result, mode="RGBA")


# Save refined portrait

refined_image.save(refined_path)

print("Refined portrait saved to:", refined_path)


# Visualize mask refinement

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(alpha, cmap="gray")
axes[0].set_title("Original Alpha Mask")

axes[1].imshow(alpha_refined, cmap="gray")
axes[1].set_title("Refined Alpha Mask")

axes[2].imshow(refined_image)
axes[2].set_title("Refined Portrait")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()

print("STEP 5 completed!")


# =================================================================================================
# STEP 6 - BACKGROUND REPLACEMENT & COMPOSITING
# =================================================================================================

print("\n========== STEP 6: BACKGROUND REPLACEMENT ==========")


# Load segmented portrait (RGBA)

foreground = Image.open(
    refined_path
).convert("RGBA")


# Load galaxy background

background = Image.open(
    background_path
).convert("RGB")


print("Foreground size:", foreground.size)
print("Background size:", background.size)


# Resize background to match portrait dimensions

background = background.resize(
    foreground.size,
    Image.Resampling.LANCZOS
)


# Convert background to RGBA

background = background.convert("RGBA")


# Convert images to NumPy arrays (0-1)

foreground_array = np.array(foreground).astype(np.float32) / 255.0

background_array = np.array(background).astype(np.float32) / 255.0


# Extract RGB and Alpha channels

foreground_rgb = foreground_array[:, :, :3]

alpha = foreground_array[:, :, 3:4]


# Alpha compositing

final_array = (
    foreground_rgb * alpha +
    background_array[:, :, :3] * (1 - alpha)
)


# Convert result to uint8 (0-255)

final_array = np.clip(
    final_array * 255,
    0,
    255
).astype(np.uint8)


# Create final RGB image

final_image = Image.fromarray(final_array, mode="RGB")


# Save final image

final_image.save(output_path2)


# Display final result

plt.figure(figsize=(10, 10))

plt.imshow(final_image)
plt.title("Final Portrait - Galaxy Background")
plt.axis("off")

plt.show()


print("STEP 6 completed!")
print("Final image saved to:", output_path2)


# =================================================================================================
# END OF PROJECT
# =================================================================================================

print("\nPROJECT COMPLETED SUCCESSFULLY!")
