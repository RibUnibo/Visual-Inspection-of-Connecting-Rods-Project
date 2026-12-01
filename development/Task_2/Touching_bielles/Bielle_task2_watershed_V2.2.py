import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

FILL = False

def watershed():
    """Esegue la segmentazione Watershed su un'immagine di bielle, con visualizzazione passo-passo.
    L'immagine viene caricata, binarizzata, e poi vengono trovati lo sfondo sicuro, il primo piano sicuro, e la zona incognita.
    Infine, viene applicato il Watershed e visualizzati i risultati.
    In particolare viene mostrato come riempire i fori nelle bielle prima di applicare il Watershed, per migliorare la segmentazione!!!
    """
    
    img = cv2.imread(r'ispezione-bielle-immagini\TESI51.BMP')
    if img is None:
        print("Errore: Immagine non trovata.")
        return
    img_RGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    plt.figure(figsize=(12, 8))
    
    plt.subplot(231)
    plt.title("Immagine Originale")
    plt.imshow(img_gray, cmap='gray')
    
    
    plt.subplot(232)
    plt.title("Soglia (Otsu)")
    _, imgThresh = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    plt.imshow(imgThresh, cmap='gray')
    
    
    # # Pulizia del rumore
    kernel = np.ones((1,1), np.uint8)
    imgClean = cv2.morphologyEx(imgThresh, cv2.MORPH_OPEN, kernel)
    
    # imgClean = imgThresh.copy()  # Se non vuoi fare la pulizia, usa direttamente l'immagine binarizzata
    
    if FILL:
        # Trovo solo i contorni ESTERNI (ignorando i buchi interni)
        contours, _ = cv2.findContours(imgClean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Creo un'immagine completamente nera delle stesse dimensioni
        imgFilled = np.zeros_like(imgClean)
        
        # Disegno i contorni trovati riempiendoli di bianco (-1 o cv2.FILLED)
        cv2.drawContours(imgFilled, contours, -1, 255, thickness=cv2.FILLED)
    elif not FILL:
        imgFilled = imgClean.copy()  # Se non vuoi riempire i fori, usa direttamente l'immagine pulita
    
    plt.subplot(233)
    plt.title("Fori Riempiti")
    plt.imshow(imgFilled, cmap='gray')
    
    # Da qui in poi uso imgFilled al posto dell'immagine con i buchi
    
    # Trovo lo SFONDO SICURO
    kernel = np.ones((3,3), np.uint8)
    sure_bg = cv2.dilate(imgFilled, kernel, iterations=3)
    
    plt.subplot(234)
    plt.title("Distance Transform")
    distTrans = cv2.distanceTransform(imgFilled, cv2.DIST_L2, 5)
    plt.imshow(distTrans, cmap='jet')
    
    plt.subplot(235)
    plt.title("Primo Piano (Semi)")
    # Trovo il PRIMO PIANO SICURO. Alziamo leggermente la soglia al 50% 
    # per separare meglio i pezzi sovrapposti se ce ne sono.
    _, sure_fg = cv2.threshold(distTrans, 0.5 * distTrans.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    plt.imshow(sure_fg, cmap='gray')
    
    # Trovo la ZONA INCOGNITA (i bordi)
    unknown = cv2.subtract(sure_bg, sure_fg)
    
    plt.subplot(236)
    plt.title("Markers Iniziali")
    # Calcolo i componenti connessi sui "semi" (sure_fg)
    _, markers = cv2.connectedComponents(sure_fg)
    
    # Prepara i markers per il Watershed
    markers = markers + 1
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
    
    plt.draw() # Disegna la finestra
    print("Premi un tasto qualsiasi sulla finestra del grafico per chiuderla...")
    plt.waitforbuttonpress(0) # Attende all'infinito la pressione di un tasto o clic
    plt.close() # Chiude la figura e fa proseguire lo script

if __name__ == '__main__':
    watershed()