import cv2 
import numpy as np
import matplotlib.pyplot as plt
PLOTS = True

# filter = 'Type1'
filter = 'Type2'
# filter = 'Type3'

image = cv2.imread(r"ispezione-bielle-immagini\TESI92.BMP", cv2.IMREAD_GRAYSCALE)
original_image = cv2.imread(r"ispezione-bielle-immagini\TESI92.BMP", cv2.IMREAD_GRAYSCALE)

img = image.copy()

# Otteniamo le dimensioni attuali
height, width = img.shape[:2]

# Decidiamo il fattore di scala (es. ingrandiamo del doppio: 2.0)
scale_factor = 2.0 

# Calcoliamo le nuove dimensioni
new_width = int(width * scale_factor)
new_height = int(height * scale_factor)

# Ridimensioniamo l'immagine. Usiamo l'interpolazione CUBICA perché 
# è la migliore quando si ingrandisce un'immagine (rende i bordi più morbidi).
img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_CUBIC)

image = img.copy()

image_blur = cv2.medianBlur(image, ksize = 3)

# denoised_image = cv2.fastNlMeansDenoising(image_blur, None, h=5, templateWindowSize = 7, searchWindowSize = 15)

kernel = np.ones((5,5), np.uint8)
image_fin = cv2.morphologyEx(image_blur, cv2.MORPH_OPEN, kernel)
# image_fin = cv2.morphologyEx(image_blur, cv2.MORPH_CLOSE, kernel)
# image_fin = image_blur.copy()

denoised_image = cv2.bilateralFilter(image_fin, 7, 30, 30)
# denoised_image = image_fin

_, denoised_image = cv2.threshold(denoised_image, 50, 255, cv2.THRESH_OTSU)

if PLOTS:
    plt.figure(figsize=(10,5))

    plt.subplot(1, 2, 1)
    plt.title("Originale")
    plt.imshow(original_image, cmap='gray')

    plt.subplot(1, 2, 2)
    plt.title("Median + NlMeans")
    plt.imshow(denoised_image, cmap='gray', vmin=0, vmax=255)
    plt.show()

psnr_val = cv2.PSNR(original_image, denoised_image)
print(f"PSNR: {psnr_val}")

# cv2.imwrite("Blur5_BF7-45-35.jpg", denoised_image)