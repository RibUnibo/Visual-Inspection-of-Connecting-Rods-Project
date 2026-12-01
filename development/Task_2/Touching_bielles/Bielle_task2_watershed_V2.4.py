import cv2
import numpy as np
import matplotlib.pyplot as plt

def process_single_image_watershed_adaptive():
    # 1. Caricamento e Resize
    img = cv2.imread(r'ispezione-bielle-immagini\TESI51.BMP')
    if img is None:
        print("Errore caricamento immagine.")
        return

    scale_factor = 4.0 
    img_resized = cv2.resize(img, (0, 0), fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_CUBIC)
    
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    img_bgr = img_resized.copy()

    # Adesso biniarizziamo usando l'immagine
    
    clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(18, 18))
    gray_normalized = clahe.apply(gray)
    _, thresh = cv2.threshold(gray_normalized, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    edges = cv2.Canny(gray, 50, 150)
    mask_tagliata = cv2.subtract(thresh, edges)
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(mask_tagliata, cv2.MORPH_OPEN, kernel, iterations=2)
    contours, _ = cv2.findContours(opening, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        cv2.drawContours(opening, [cnt], 0, 255, -1)  # Riempie i contorni
    kernel_erode = np.ones((7,7), np.uint8)
    erosion = cv2.erode(opening, kernel_erode, iterations=1)
    sure_bg = cv2.dilate(erosion, kernel, iterations=3)
    dist_transform = cv2.distanceTransform(erosion, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist_transform, 0.5 * dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(img_bgr, markers)
    img_bgr[markers == -1] = [255, 0, 0]  # Contorni in rosso
    plt.figure(figsize=(12, 8))
    plt.subplot(121)
    plt.title("Immagine Originale")
    plt.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.subplot(122)
    plt.title("Risultato Watershed")
    plt.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.show()
    
    
    
    
    
    
    

if __name__ == "__main__":
    process_single_image_watershed_adaptive()