import glob
import cv2

files = glob.glob("data/subset_50/*.*")
print(f"Found {len(files)} images")

if files:
    img = cv2.imread(files[0], cv2.IMREAD_GRAYSCALE)
    print("First image shape:", img.shape, "dtype:", img.dtype)