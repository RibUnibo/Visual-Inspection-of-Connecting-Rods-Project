import cv2
import numpy as np
from skimage.feature import peak_local_max

# 1. Caricamento immagine
# Assicurati che il percorso sia corretto rispetto a dove esegui lo script
img = cv2.imread(r'ispezione-bielle-immagini\TESI51.BMP')  
if img is None:
    print("Errore: Immagine non trovata. Controlla il percorso.")
    exit()
    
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

output_img = img.copy()

# 2. Binarizzazione INVERSA
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
# Usiamo THRESH_BINARY_INV per far diventare bianche le bielle scure 
_, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

cv2.imshow("1. Binarizzata", thresh)
cv2.waitKey(0)

# --- INIZIO RIEMPIMENTO FORI CON GERARCHIE ---
# Usiamo RETR_CCOMP per avere la gerarchia a due livelli
contours, hierarchy = cv2.findContours(thresh, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

# Creiamo una copia per non sporcare l'immagine originale
thresh_filled = thresh.copy()

if hierarchy is not None:
    # Iteriamo su tutti i contorni trovati e le rispettive gerarchie
    for i, cnt in enumerate(contours):
        # hierarchy[0][i][3] è l'indice del "Genitore". 
        # Se è diverso da -1, significa che questo contorno è racchiuso dentro un altro (è un foro)
        if hierarchy[0][i][3] != -1: 
            # Disegniamo il foro riempiendolo di bianco (thickness=-1)
            cv2.drawContours(thresh_filled, [cnt], 0, 255, -1)

cv2.imshow("1b. Fori Riempiti", thresh_filled)
cv2.waitKey(0)

# 3. Preparazione per il Watershed
sure_bg = cv2.dilate(thresh_filled, np.ones((3,3), np.uint8), iterations=3)

cv2.imshow("2. Sfondo Sicuro", sure_bg)
cv2.waitKey(0)

# Troviamo il primo piano sicuro
dist_transform = cv2.distanceTransform(thresh_filled, cv2.DIST_L2, 5)
# Applica smoothing alla distance transform per uniformare i picchi
dist_transform_smooth = cv2.bilateralFilter(dist_transform, d=9, sigmaColor=75, sigmaSpace=75)

# Normalizziamo per visualizzare meglio (opzionale, solo per debug)
cv2.imshow("2b. Distance Transform", dist_transform_smooth / dist_transform_smooth.max())  
cv2.waitKey(0)

# --- LA MAGIA AVVIENE QUI ---
# Invece di un valore fisso (5), usiamo il 25% o 30% del valore massimo della distanza.
# Questo "alza il livello dell'acqua" sommergendo le connessioni deboli (le selle) 
# e separando le bielle che si toccano in "isole" distinte.
soglia_percentuale = 0.26
_, sure_fg = cv2.threshold(dist_transform, soglia_percentuale * dist_transform.max(), 255, 0)

# Riduciamo drasticamente il kernel! 15x15 è troppo grande e distrugge le forme.
# Usiamo un kernel 3x3 o 5x5 solo per pulire i bordini sfilacciati.
kernel = np.ones((5, 5), np.uint8)

# Usiamo una leggera EROSIONE invece dell'apertura. L'erosione è perfetta per 
# "spezzare" i fili sottili che ancora tengono unite due bielle dopo la soglia.
sure_fg = cv2.erode(sure_fg, kernel, iterations=1)

sure_fg = np.uint8(sure_fg)

kernel_el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
sure_fg = cv2.morphologyEx(sure_fg, cv2.MORPH_OPEN, kernel_el)

cv2.imshow("3. Primo Piano Sicuro", sure_fg)
cv2.waitKey(0)

# Troviamo l'area sconosciuta (i bordi di contatto)
unknown = cv2.subtract(sure_bg, sure_fg)


# 4. Creazione dei marker per il Watershed
_, markers = cv2.connectedComponents(sure_fg)
markers = markers + 1          # Lo sfondo diventa 1 (non 0)
markers[unknown == 255] = 0    # L'area di confine diventa 0

# 5. Applicazione del Watershed
markers = cv2.watershed(img, markers)

for marker_val in np.unique(markers):
    if marker_val <= 1:
        continue
    
    # Maschera della singola biella
    mask_solid = np.zeros_like(gray, dtype=np.uint8)
    mask_solid[markers == marker_val] = 255
    
    # --- NOVITÀ: SVUOTIAMO I FORI ---
    # Usiamo cv2.bitwise_and tra la maschera solida e il 'thresh' originale (quello con i buchi).
    # Poiché nel thresh originale la biella è bianca (255) e i buchi sono neri (0),
    # l'operazione AND manterrà bianco solo dove c'è metallo, svuotando i fori.
    mask_with_holes = cv2.bitwise_and(mask_solid, thresh)
    # --------------------------------
    
    # RETR_EXTERNAL ignora i buchi interni delle bielle, prendendo solo il contorno esterno
    contours, _ = cv2.findContours(mask_with_holes, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    
    if contours:
        c = max(contours, key=cv2.contourArea)

        hull = cv2.convexHull(c)
        cv2.drawContours(output_img, [hull], 0, (0, 255, 0), 2)
        
        M = cv2.moments(hull)
        # M è un dizionario che contiene i momenti spaziali e centrali del contorno.
        # ovvero M["m00"] è l'area del contorno, M["m10"] e M["m01"] sono i momenti di primo ordine che ci permettono di calcolare il centroide.
        # per momenti si intendono delle misure che descrivono la forma del contorno, come l'area, il centroide, l'orientamento, ecc.
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            cv2.circle(output_img, (cx, cy), 5, (0, 0, 255), -1)

# Visualizzazione finale
cv2.imshow("Originale", img)
cv2.imshow("Convex Hull Individuali", output_img)
cv2.waitKey(0)
cv2.destroyAllWindows()