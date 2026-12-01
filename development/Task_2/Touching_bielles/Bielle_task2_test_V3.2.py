import cv2
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. FUNZIONE FORNITA DA TE (Taglio)
# ==========================================
def separate_rods(img, contact_points, distance, thickness):
    """
    Separa le bielle nell'immagine binaria tracciando una linea nera 
    tra i punti di contatto vicini.
    """
    # Piccola dilatazione per unire eventuali micro-fratture
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    img = cv2.dilate(img, kernel, iterations=1)

    # Erosione direzionale (1x2) per assottigliare i ponti orizzontali
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 2))
    img = cv2.erode(img, kernel, iterations=2)

    # Traccia la linea nera tra i punti se sono più vicini di 'distance'
    for i in range(len(contact_points)):
        for j in range(i + 1, len(contact_points)):
            if np.linalg.norm(np.array(contact_points[i]) - np.array(contact_points[j])) < distance:
                # Draw a black line between the contact points
                cv2.line(img, contact_points[i], contact_points[j], 0, thickness)

    return img

# ==========================================
# 2. FUNZIONE DI SUPPORTO (Trova i punti)
# ==========================================
def get_contact_points(bin_image):
    """
    Trova i punti di contatto (le "valli") usando i difetti di convessità.
    Restituisce una lista di coordinate (x, y).
    """
    contours, _ = cv2.findContours(bin_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    points = []
    
    for cnt in contours:
        # Se l'area è grande, assumiamo che siano bielle attaccate
        if cv2.contourArea(cnt) > 6000:
            hull = cv2.convexHull(cnt, returnPoints=False)
            defects = cv2.convexityDefects(cnt, hull)
            
            if defects is not None:
                for i in range(defects.shape[0]):
                    s, e, f, d = defects[i, 0]
                    # 'd' è la profondità. Dividiamo per 256 per avere i pixel.
                    # Filtriamo solo le valli molto profonde (es. > 20 pixel)
                    if d / 256.0 > 20: 
                        far = tuple(cnt[f][0]) # Punto più profondo della concavità
                        points.append(far)
    return points

# ==========================================
# 3. PIPELINE PRINCIPALE
# ==========================================
def process_with_your_logic(image_path):
    # 1. Caricamento e Binarizzazione
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print(f"Errore caricamento immagine: {image_path}")
        return
        
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # Filtro mediano per la polvere e Thresholding Otsu
    img_filtered = cv2.medianBlur(img_gray, 5)
    _, thresh = cv2.threshold(img_filtered, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    
    # 2. Rilevamento Punti di Contatto
    contact_points = get_contact_points(thresh)
    
    # Immagine di debug per mostrare i punti trovati (pallini rossi)
    debug_points_img = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)
    for pt in contact_points:
        cv2.circle(debug_points_img, pt, 5, (255, 0, 0), -1) # Rosso in RGB per plt
        
    # 3. Applicazione della TUA funzione
    # Impostiamo una distanza massima di 100 pixel tra i punti per autorizzare il taglio
    # e uno spessore della linea di taglio di 3 pixel.
    separated_thresh = thresh.copy()
    separated_thresh = separate_rods(separated_thresh, contact_points, distance=100, thickness=3)
    
    # 4. Estrazione risultati (Opzionale: per colorare i pezzi separati)
    final_output = np.zeros_like(img_bgr)
    contours, _ = cv2.findContours(separated_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for i, cnt in enumerate(contours):
        if cv2.contourArea(cnt) > 1000: # Ignora micro-rumori
            color = (0, 255, 0) if i % 2 == 0 else (0, 165, 255) # Colori alternati
            cv2.drawContours(final_output, [cnt], -1, color, -1)

    # ==========================================
    # VISUALIZZAZIONE IN SUBPLOTS
    # ==========================================
    plt.figure(figsize=(16, 10))
    
    plt.subplot(2, 2, 1)
    plt.title("1. Originale")
    plt.imshow(img_gray, cmap='gray')
    plt.axis('off')
    
    plt.subplot(2, 2, 2)
    plt.title("2. Binarizzazione (Otsu)")
    plt.imshow(thresh, cmap='gray')
    plt.axis('off')
    
    plt.subplot(2, 2, 3)
    plt.title(f"3. Rilevamento Punti ({len(contact_points)} trovati)")
    plt.imshow(debug_points_img)
    plt.axis('off')
    
    plt.subplot(2, 2, 4)
    plt.title("4. Taglio (La tua funzione) & Risultato")
    plt.imshow(final_output)
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    # Sostituisci col percorso corretto
    process_with_your_logic(r"C:\Users\matte\Desktop\IPCV-Project\Visual-Inspection-of-Connecting-Rods-Project\immagini-task2\TESI51.BMP")