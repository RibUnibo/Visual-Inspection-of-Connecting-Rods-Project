import cv2
import numpy as np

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
# Troviamo lo sfondo sicuro (dilatando l'immagine)
# sure_bg = cv2.dilate(thresh, np.ones((3,3), np.uint8), iterations=3)
sure_bg = cv2.dilate(thresh_filled, np.ones((3,3), np.uint8), iterations=3)

cv2.imshow("2. Sfondo Sicuro", sure_bg)
cv2.waitKey(0)

# Troviamo il primo piano sicuro
# dist_transform = cv2.distanceTransform(thresh, cv2.DIST_L2, 5)
dist_transform = cv2.distanceTransform(thresh_filled , cv2.DIST_L2, 5)
cv2.imshow("2b. Distance Transform", dist_transform / dist_transform.max())  # Normalizziamo per visualizzare meglio
cv2.waitKey(0)

#  _, sure_fg = cv2.threshold(dist_transform, 0.3 * dist_transform.max(), 255, 0)
_, sure_fg = cv2.threshold(dist_transform, 6, 255, 0)
# for i in range(1, 5):
#     _, sure_fg = cv2.threshold(dist_transform, i , 255, 0)
#     cv2.imshow(f"3. Primo Piano Sicuro - Soglia {i}", sure_fg)
#     cv2.waitKey(0)
    
kernel = np.ones((17, 17), np.uint8)
sure_fg = cv2.morphologyEx(sure_fg, cv2.MORPH_OPEN, kernel)    
# sure_fg = cv2.dilate(sure_fg, kernel, iterations=1)  # Dilatazione per rendere più evidenti le aree di primo piano


sure_fg = np.uint8(sure_fg)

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
    mask = np.zeros_like(gray, dtype=np.uint8)
    mask[markers == marker_val] = 255
    
    # RETR_EXTERNAL ignora i buchi interni delle bielle, prendendo solo il contorno esterno
    # contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    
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