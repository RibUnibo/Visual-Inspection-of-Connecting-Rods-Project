import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

FILL = False

def watershed():
    img = cv2.imread(r'ispezione-bielle-immagini\TESI51.BMP')
    img_RGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    plt.figure(figsize=(12, 8))
    
    plt.subplot(231)
    plt.title("Immagine Originale")
    plt.imshow(img_gray, cmap='gray')    
    
    plt.subplot(232)
    # Crea l'oggetto CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(10,10))
    # Applica al grigio originale per normalizzare l'illuminazione
    gray_normalized = clahe.apply(img_gray)
    # ORA puoi usare Otsu in sicurezza
    _, thresh = cv2.threshold(gray_normalized, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    plt.imshow(thresh, cmap='gray')
    
    
    
    
    plt.show()

if __name__ == '__main__':
    watershed()