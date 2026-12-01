import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

FILL = True

def watershed():
    img = cv2.imread(r'ispezione-bielle-immagini\TESI51.BMP')
    
    img = cv2.resize(img, (0, 0), fx=4, fy=4)  
    
    img_RGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    plt.figure(figsize=(12, 8))
    
    plt.subplot(231)
    plt.title("Immagine Originale")
    plt.imshow(img_gray, cmap='gray')    
    
    plt.subplot(232)
    # Crea l'oggetto CLAHE
    clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(18, 18))
    # Applica al grigio originale per normalizzare l'illuminazione
    gray_normalized = clahe.apply(img_gray)
    # ORA puoi usare Otsu in sicurezza
    _, thresh = cv2.threshold(gray_normalized, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    plt.imshow(thresh, cmap='gray')
    
    plt.subplot(233)
    edges = cv2.Canny(img_gray, 50, 150)
    mask_tagliata = cv2.subtract(thresh, edges)
    plt.imshow(mask_tagliata, cmap='gray')
    
    plt.subplot(234)
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(mask_tagliata, cv2.MORPH_OPEN, kernel, iterations=2)
    plt.imshow(opening, cmap='gray')
    
    # Ora riempiamo i buchi interni delle bielele per migliorare la segmentazione
    plt.subplot(235)
    if FILL:
        contours, _ = cv2.findContours(opening, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            cv2.drawContours(opening, [cnt], 0, 255, -1)  # Riempie i contorni
    # e mostriamo l'immagine con i buchi riempiti
    plt.title("Buchi Riempiti" if FILL else "Buchi Non Riempiti")
    plt.imshow(opening, cmap='gray')
    
    
    plt.subplot(236)
    kernel_erode = np.ones((7,7), np.uint8)
    erosion = cv2.erode(opening, kernel_erode, iterations=1)
    plt.imshow(erosion, cmap='gray')
    
    # ---------------------------------------
    
    # Trovo lo SFONDO SICURO
    sure_bg = cv2.dilate(erosion, kernel, iterations=3)
    
    plt.figure("Distance Transform", figsize=(10, 5))
    plt.subplot(234)
    plt.title("Distance Transform")
    distTrans = cv2.distanceTransform(erosion, cv2.DIST_L2, 5)

    offset = 0.30 * distTrans.max() 
    soglia = distTrans.min() + offset

    # 3. APPLICAZIONE DELLA MASCHERA NUMPY
    # "Prendi tutti i pixel di distTrans che sono minori o uguali alla soglia e falli diventare 0"
    distTrans[distTrans <= soglia] = 0

    plt.imshow(distTrans, cmap='jet')
    
    plt.subplot(235)
    plt.title("Primo Piano (Semi)")
    # Trovo il PRIMO PIANO SICURO. Alziamo leggermente la soglia al 50% 
    # per separare meglio i pezzi sovrapposti se ce ne sono.
    _, sure_fg = cv2.threshold(distTrans, 0.19 * distTrans.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    plt.imshow(sure_fg, cmap='gray')
    
    # Trovo la ZONA INCOGNITA (i bordi)
    unknown = cv2.subtract(sure_bg, sure_fg)
    
    plt.subplot(236)
    plt.title("Markers Iniziali")
    # Calcolo i componenti connessi sui "semi" (sure_fg)
    _, markers = cv2.connectedComponents(sure_fg)
    
    # Prepara i markers per il Watershed
    markers = markers + 4
    markers[unknown == 255] = 0
    plt.imshow(markers, cmap='jet')
    
    plt.figure("Risultato Watershed", figsize=(10, 5))
    plt.subplot(121)
    plt.title("Markers Finali")
    # Eseguo il Watershed
    markers = cv2.watershed(img_RGB, markers)
    plt.imshow(markers, cmap='jet')
    
    plt.subplot(122)
    plt.title("Segmentazione")
    # I bordi trovati dal Watershed vengono segnati con -1. Li coloro di rosso.
    img_RGB[markers == -1] = [255, 0, 0]
    plt.imshow(img_RGB)
    
    plt.show()

if __name__ == '__main__':
    watershed()