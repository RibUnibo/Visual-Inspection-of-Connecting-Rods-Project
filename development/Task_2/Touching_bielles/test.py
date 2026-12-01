import cv2
import matplotlib.pyplot as plt

# 1. Caricamento dell'immagine in scala di grigi
# (Modifica il percorso se la cartella si chiama diversamente)
path = r"ispezione-bielle-immagini\TESI51.BMP"
img_gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

img_gray = cv2.resize(img_gray, (0, 0), fx=4, fy=4)  # Ingrandisce l'immagine per una migliore visualizzazione

if img_gray is None:
    print(f"Errore: Impossibile trovare l'immagine {path}")
else:
    # 2. Pre-processing: un leggero blur per togliere il rumore "Salt & Pepper"
    # L'Adaptive Threshold è molto sensibile al rumore locale, il blur è d'obbligo.
    img_blurred = cv2.medianBlur(img_gray, 5)

    # 3. Adaptive Thresholding
    # Usiamo THRESH_BINARY_INV per avere bielle bianche su sfondo nero
    # 15 = blockSize (dimensione dell'area locale analizzata, deve essere dispari)
    # 2 = C (costante sottratta alla media calcolata)
    img_adaptive = cv2.adaptiveThreshold(
        img_blurred, 
        255, 
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY_INV, 
        9, 
        4
    )

    # 4. Visualizzazione in Subplots
    titles = ['1. Originale (Grigio)', '2. Median Blur', '3. Adaptive Threshold']
    images = [img_gray, img_blurred, img_adaptive]

    plt.figure(figsize=(15, 5))
    
    for i in range(3):
        plt.subplot(1, 3, i+1)
        plt.imshow(images[i], cmap='gray')
        plt.title(titles[i])
        plt.axis('off') # Nascondiamo gli assi per pulizia visiva

    plt.tight_layout()
    plt.show()