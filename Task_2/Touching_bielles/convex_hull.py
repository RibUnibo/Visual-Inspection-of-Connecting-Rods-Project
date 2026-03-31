import cv2
import numpy as np

# 1. Caricamento immagine
# Assicurati che il percorso sia corretto rispetto a dove esegui lo script
img = cv2.imread(r'ispezione-bielle-immagini\TESI51.BMP')  
if img is None:
    print("Errore: Immagine non trovata. Controlla il percorso.")
    exit()

output_img = img.copy()

# 2. Binarizzazione INVERSA
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
# Usiamo THRESH_BINARY_INV per far diventare bianche le bielle scure 
_, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

cv2.imshow("1. Binarizzata", thresh)
cv2.waitKey(0)


# 3. Preparazione per il Watershed
# Troviamo lo sfondo sicuro (dilatando l'immagine)
sure_bg = cv2.dilate(thresh, np.ones((3,3), np.uint8), iterations=3)

cv2.imshow("2. Sfondo Sicuro", sure_bg)
cv2.waitKey(0)

# Troviamo il primo piano sicuro
dist_transform = cv2.distanceTransform(thresh, cv2.DIST_L2, 5)
# SOGLIA ABBASSATA A 0.3: serve a evitare che la biella venga divisa in due
# a causa della parte centrale più sottile rispetto agli anelli
_, sure_fg = cv2.threshold(dist_transform, 0.3 * dist_transform.max(), 255, 0)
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

# 6. Estrazione e Convex Hull
for marker_val in np.unique(markers):
    if marker_val <= 1:
        continue
    
    mask = np.zeros_like(gray, dtype=np.uint8)
    mask[markers == marker_val] = 255
    
    # RETR_EXTERNAL ignora i buchi interni delle bielle, prendendo solo il contorno esterno
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        c = max(contours, key=cv2.contourArea)
        
        hull = cv2.convexHull(c)
        cv2.drawContours(output_img, [hull], 0, (0, 255, 0), 2)
        
        M = cv2.moments(hull)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            cv2.circle(output_img, (cx, cy), 5, (0, 0, 255), -1)

# Visualizzazione finale
cv2.imshow("Originale", img)
cv2.imshow("Convex Hull Individuali", output_img)
cv2.waitKey(0)
cv2.destroyAllWindows()