import cv2
import numpy as np
import matplotlib.pyplot as plt

def process_and_segment_rods(image_path, resize_factor=4, area_max_bielletta=70000):
    """
    Processa l'immagine per separare le bielle. 
    Usa il Watershed e un 'taglio chirurgico' (Convexity Defects) come fallback per i blocchi uniti.
    """
    # ==========================================
    # 1. CARICAMENTO E PRE-PROCESSING
    # ==========================================
    img_original = cv2.imread(image_path)
    if img_original is None:
        print(f"Errore: Impossibile caricare l'immagine {image_path}")
        return

    # Ingrandimento (usato nel codice originale per facilitare l'analisi dei fori/bordi)
    img = cv2.resize(img_original, None, fx=resize_factor, fy=resize_factor, interpolation=cv2.INTER_LANCZOS4)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Binarizzazione (Otsu Inverse: Bielle bianche, sfondo nero)
    _, bin_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # ==========================================
    # 2. PULIZIA MORFOLOGICA E RIEMPIMENTO FORI
    # ==========================================
    kernel_circ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_small = np.ones((3, 3), np.uint8)

    # Apertura per rimuovere il rumore (iron powder)
    bin_img_opened = cv2.morphologyEx(bin_img, cv2.MORPH_OPEN, kernel_circ, iterations=2)

    # Riempimento dei fori (Solidificazione per il Watershed)
    cnts, _ = cv2.findContours(bin_img_opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bin_solid = np.zeros_like(bin_img_opened)
    for c in cnts:
        cv2.drawContours(bin_solid, [c], 0, 255, -1)

    # Erosione per staccare leggermente i bordi prima del calcolo delle distanze
    bin_ready = cv2.erode(bin_solid, kernel_small, iterations=4)

    # ==========================================
    # 3. PREPARAZIONE WATERSHED
    # ==========================================
    # Sfondo sicuro (Sure Background)
    kernel_bg = np.ones((3, 3), np.uint8)
    sure_bg = cv2.dilate(bin_ready, kernel_bg, iterations=3)

    # Trasformata di Distanza e Primo Piano Sicuro (Sure Foreground)
    dist = cv2.distanceTransform(bin_ready, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist, 0.2 * dist.max(), 255, cv2.THRESH_BINARY)
    sure_fg = sure_fg.astype(np.uint8)

    # Zona incognita
    unknown = cv2.subtract(sure_bg, sure_fg)

    # Markers per il Watershed
    _, markers = cv2.connectedComponents(sure_fg)
    markers += 1
    markers[unknown == 255] = 0

    # ==========================================
    # 4. ESECUZIONE WATERSHED
    # ==========================================
    # Usiamo un'immagine a 3 canali creata dalla maschera solida per un watershed pulito
    img_watershed_base = cv2.cvtColor(bin_solid, cv2.COLOR_GRAY2BGR)
    markers = cv2.watershed(img_watershed_base, markers)

    # Immagine a colori per il risultato finale in cui disegnare i contorni
    img_out = img.copy()
    
    # ==========================================
    # 5. ESTRAZIONE CONTORNI E TAGLIO CHIRURGICO (PIANO B)
    # ==========================================
    labels = np.unique(markers)
    final_contours = []

    for label in labels:
        if label <= 1: 
            continue # Ignora sfondo e bordi del watershed (-1)

        # Maschera del singolo oggetto trovato dal Watershed
        target = np.where(markers == label, 255, 0).astype(np.uint8)
        current_area = cv2.countNonZero(target)

        # SE L'OGGETTO È TROPPO GRANDE -> TAGLIO FORZATO
        if current_area > area_max_bielletta:
            print(f"Area {current_area} rilevata (> {area_max_bielletta}). Applico taglio chirurgico...")
            
            cnts, _ = cv2.findContours(target, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts: continue
            c = cnts[0]

            hull = cv2.convexHull(c, returnPoints=False)
            defects = cv2.convexityDefects(c, hull)

            if defects is not None:
                # Ordina i difetti in base alla profondità della "valle"
                defects = sorted(defects, key=lambda x: x[0][3], reverse=True)
                
                if len(defects) >= 2:
                    p1 = tuple(c[defects[0][0][2]][0])
                    p2 = tuple(c[defects[1][0][2]][0])
                    
                    # Taglio la maschera tracciando una linea nera tra le due concavità massime
                    cv2.line(target, p1, p2, 0, thickness=5) 
                    
                    # Ricalcolo i contorni sui pezzi appena separati
                    new_cnts, _ = cv2.findContours(target, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    for nc in new_cnts:
                        if cv2.contourArea(nc) > 1000: # Filtra frammenti spazzatura creati dal taglio
                            final_contours.append(nc)
                    print("--> Taglio completato con successo.")
                else:
                    final_contours.append(c) # Fallback se non trova 2 valli valide
            else:
                final_contours.append(c)
        
        # SE L'OGGETTO È DI DIMENSIONI NORMALI -> Lo teniamo com'è
        else:
            cnts, _ = cv2.findContours(target, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts: 
                final_contours.append(cnts[0])

    # Disegna tutti i contorni definitivi (in rosso)
    cv2.drawContours(img_out, final_contours, -1, (255, 0, 0), 3) # Colore in RGB per Matplotlib

    # ==========================================
    # 6. VISUALIZZAZIONE IN SUBPLOTS
    # ==========================================
    plt.figure(figsize=(18, 10))

    plt.subplot(2, 3, 1)
    plt.imshow(gray, cmap='gray')
    plt.title('1. Immagine Originale (Grigio)')
    plt.axis('off')

    plt.subplot(2, 3, 2)
    plt.imshow(bin_img, cmap='gray')
    plt.title('2. Binarizzazione (Otsu)')
    plt.axis('off')

    plt.subplot(2, 3, 3)
    plt.imshow(bin_ready, cmap='gray')
    plt.title('3. Maschera Solida (Fori Riempiti + Erosione)')
    plt.axis('off')

    plt.subplot(2, 3, 4)
    plt.imshow(dist, cmap='inferno')
    plt.title('4. Trasformata di Distanza')
    plt.axis('off')

    plt.subplot(2, 3, 5)
    # Mostriamo i markers in falsi colori. Sostituiamo i -1 e 0 per una visualizzazione pulita.
    markers_disp = np.ma.masked_where(markers <= 1, markers) 
    plt.imshow(sure_bg, cmap='gray') # Sfondo
    plt.imshow(markers_disp, cmap='tab20', alpha=0.8) # Sovrapposizione markers
    plt.title('5. Markers del Watershed')
    plt.axis('off')

    plt.subplot(2, 3, 6)
    plt.imshow(cv2.cvtColor(img_out, cv2.COLOR_BGR2RGB))
    plt.title(f'6. Risultato Finale ({len(final_contours)} pezzi trovati)')
    plt.axis('off')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Inserisci qui il nome della tua immagine
    process_and_segment_rods("C:\\Users\\matte\\Desktop\\IPCV-Project\\Visual-Inspection-of-Connecting-Rods-Project\\immagini-task2\\TESI51.BMP")