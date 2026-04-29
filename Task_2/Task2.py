# Convertito automaticamente da Jupyter Notebook

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

def load_task_images(image_list, folder_path):
    """
    Carica una lista di immagini da una specifica cartella e le salva in un dizionario.
    
    Argomenti:
    - image_list: Lista (list) contenente i nomi dei file immagine.
    - folder_path: Percorso (stringa) della cartella contenente le immagini.
    
    Ritorna:
    - Un dizionario nel formato {'nome_immagine.bmp': matrice_immagine_cv2}
    """
    images_dict = {}
    
    for img_name in image_list:
        # Crea il percorso completo unendo la cartella al nome del file
        img_path = os.path.join(folder_path, img_name)
        
        # Carica l'immagine in scala di grigi (IMREAD_GRAYSCALE)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        
        if img is None:
            print(f"⚠️ Attenzione: Immagine '{img_name}' non trovata in '{img_path}'.")
        else:
            images_dict[img_name] = img
            
    print(f"------- Caricamento completato: {len(images_dict)}/{len(image_list)} immagini caricate con successo. -------")
    return images_dict

# 1. Definiamo la LISTA delle immagini (usando le parentesi quadre)
imgs_task2 = [
    'TESI44.bmp', 'TESI47.bmp', 'TESI48.bmp', 'TESI49.bmp',
    'TESI50.bmp', 'TESI51.bmp', 'TESI90.bmp', 'TESI92.bmp', 'TESI98.bmp'
]

# 2. Definiamo il percorso della cartella
# Se la cartella è allo stesso livello del file .ipynb, basta mettere il nome:
folder = "C:\\Users\\matte\\Desktop\\IPCV-Project\\Visual-Inspection-of-Connecting-Rods-Project\\immagini-task2" 
# Se invece è nella cartella superiore rispetto al notebook, usa: "../ispezione-bielle-immagini"

# 3. Richiamiamo la funzione
task2_data = load_task_images(imgs_task2, folder)

def plot_images_with_histograms(processed_dict):
    """
    Crea un unico grande grafico contenente le immagini originali, denoisate 
    e i rispettivi istogrammi affiancati.
    """
    num_images = len(processed_dict)
    
    # Creiamo una griglia con "num_images" righe e 4 colonne
    # 4 Colonne: Origine | Istogramma Orig | Denoised | Istogramma Denoised
    # L'altezza della figura si adatta dinamicamente al numero di immagini (4 pollici per riga)
    fig, axs = plt.subplots(nrows=num_images, ncols=2, figsize=(24, 4 * num_images))
    fig.suptitle('Confronto Denoising e Istogrammi', fontsize=22, y=1.02, fontweight='bold')

    for i, (img_names, img_data) in enumerate(processed_dict.items()):
        # orig_img = processed_dict[i]
        # denoised_img = data['denoised']
        
        # --- COLONNA 0: Immagine Originale ---
        axs[i, 0].imshow(img_data, cmap='gray')
        axs[i, 0].set_title(img_names, fontsize=15)
        axs[i, 0].axis('off')
        
        # --- COLONNA 1: Istogramma Originale ---
        axs[i, 1].hist(img_data.ravel(), bins=256, range=[0, 256], color='gray', alpha=0.8)
        axs[i, 1].set_title('Istogramma ', fontsize=15)
        axs[i, 1].set_xlim([0, 256])
        # axs[i, 1].set_ylim([0, 3000])

        axs[i, 1].grid(True, linestyle='--', alpha=0.5)
        
    # Ottimizza gli spazi per non far sovrapporre i titoli
    plt.tight_layout()
    plt.show()
    
plot_images_with_histograms(task2_data)

def apply_denoising(images_dict):
    """
    Applica una pipeline di denoising (MedianBlur + GaussianBlur) a un dizionario di immagini.
    
    Argomenti:
    - images_dict: Dizionario nel formato {'nome_file': matrice_immagine}
    
    Ritorna:
    - Un nuovo dizionario strutturato: {'nome_file': {'original': img, 'denoised': img}}
    """
    processed_dict = {}
    
    for img_name, img in images_dict.items():
        # 1. Filtro Mediano (Fondamentale per rimuovere il rumore impulsivo "Salt & Pepper")
        # Usiamo un kernel 5x5 che è molto efficace per la polvere
        median_filtered = cv2.medianBlur(img, 3)
        
        # 2. Filtro Gaussiano (Per uno smoothing aggiuntivo e ammorbidire i bordi)
        # Usiamo un kernel 3x3 per non sfocare troppo i contorni delle bielle
        final_denoised = cv2.GaussianBlur(median_filtered, (3, 3), 0)
        
        # Salviamo sia l'originale che il risultato nel nuovo dizionario
        processed_dict[img_name] = {
            'original': img,
            'denoised': final_denoised
        }
        
    print("✅ Filtraggio completato su tutte le immagini.")
    return processed_dict

processed_img = apply_denoising(task2_data)

# Extract only the denoised images for plotting
denoised_dict = {name: data['denoised'] for name, data in processed_img.items()}
plot_images_with_histograms(denoised_dict)

def process_single_image_watershed(img):
    """
    Riceve il ritaglio (ROI) con le bielle attaccate.
    Le ingrandisce 3x, applica Watershed e, se fallisce, usa il Taglio Chirurgico.
    """
    height, width = img.shape[:2]
    scale_factor = 3.0 
    new_width = int(width * scale_factor)
    new_height = int(height * scale_factor)
    img_resized = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
    
    if len(img_resized.shape) == 3:
        gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
        img_bgr = img_resized.copy()
    else:
        gray = img_resized.copy()
        img_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    
    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Riempimento fori
    contours_all, hierarchy_all = cv2.findContours(thresh, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    thresh_filled = thresh.copy()
    if hierarchy_all is not None:
        for i, cnt in enumerate(contours_all):
            if hierarchy_all[0][i][3] != -1: 
                cv2.drawContours(thresh_filled, [cnt], 0, 255, -1)
                
    # Preparazione Watershed
    sure_bg = cv2.dilate(thresh_filled, np.ones((3,3), np.uint8), iterations=3)
    dist_transform = cv2.distanceTransform(thresh_filled, cv2.DIST_L2, 5)
    
    _, sure_fg = cv2.threshold(dist_transform, 0.32 * dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    
    unknown = cv2.subtract(sure_bg, sure_fg)
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(img_bgr, markers)
    
    extracted_pieces = []
    
    # SOGLIA TAGLIO: A scala 1:1 è ~18000. A scala 3x l'area è 9 volte più grande (3^2 = 9)
    # Quindi 18000 * 9 = 162000. Arrotondiamo a 150000 per sicurezza.
    AREA_MASSIMA_BIELLA_SINGOLA = 12600 
    
    # Estrazione pezzi ed eventuale TAGLIO CHIRURGICO
    for marker_val in np.unique(markers):
        if marker_val <= 1: continue
            
        mask_solid = np.zeros_like(gray, dtype=np.uint8)
        mask_solid[markers == marker_val] = 255
        area_blocco = cv2.countNonZero(mask_solid)
        
        if area_blocco < 1000: continue
            
        # --- IL PIANO B: Taglio Chirurgico ---
        if area_blocco > AREA_MASSIMA_BIELLA_SINGOLA:
            c_giant, _ = cv2.findContours(mask_solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if c_giant:
                hull = cv2.convexHull(c_giant[0], returnPoints=False)
                defects = cv2.convexityDefects(c_giant[0], hull)
                if defects is not None:
                    defects = sorted(defects, key=lambda x: x[0][3], reverse=True)
                    if len(defects) >= 2:
                        p1 = tuple(c_giant[0][defects[0][0][2]][0])
                        p2 = tuple(c_giant[0][defects[1][0][2]][0])
                        cv2.line(mask_solid, p1, p2, 0, thickness=5) # Taglio netto
        
        # Estrazione definitiva post-taglio
        final_contours, _ = cv2.findContours(mask_solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in final_contours:
            if cv2.contourArea(c) < 1000: continue 
            
            single_piece_mask_solid = np.zeros_like(gray, dtype=np.uint8)
            cv2.drawContours(single_piece_mask_solid, [c], -1, 255, -1)
            mask_with_holes = cv2.bitwise_and(single_piece_mask_solid, thresh)
                
            extracted_pieces.append({
                "mask": mask_with_holes,
            })
            
    return extracted_pieces, thresh

# def process_single_image_watershed(img):
#     """
#     Riceve un'immagine originale, esegue il resize e applica l'algoritmo Watershed.
#     Codice epurato da operazioni morfologiche distruttive e ottimizzato per oggetti oblunghi.
#     """
#     # 1. Resize (Fattore 2.0)
#     height, width = img.shape[:2]
#     scale_factor = 3.0 
#     new_width = int(width * scale_factor)
#     new_height = int(height * scale_factor)
#     img_resized = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
    
#     # 2. Binarizzazione INVERSA
#     if len(img_resized.shape) == 3:
#         gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
#         img_bgr = img_resized.copy()
#     else:
#         gray = img_resized.copy()
#         img_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    
#     # ----------------- Aggiunta di CLAHE per migliorare il contrasto locale -----------------
#     clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
#     gray = clahe.apply(gray)
#     # ---------------------------------------------------------------------------------------------------
#     _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
#     # 3. Riempimento Fori per la preparazione al Watershed
#     contours_all, hierarchy_all = cv2.findContours(thresh, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
#     thresh_filled = thresh.copy()
    
#     if hierarchy_all is not None:
#         for i, cnt in enumerate(contours_all):
#             if hierarchy_all[0][i][3] != -1: 
#                 cv2.drawContours(thresh_filled, [cnt], 0, 255, -1)
                
#     # 4. Preparazione per il Watershed
#     sure_bg = cv2.dilate(thresh_filled, np.ones((3,3), np.uint8), iterations=3)
#     dist_transform = cv2.distanceTransform(thresh_filled, cv2.DIST_L2, 5)
    
#     # ----------------------------------------------
#     soglia_percentuale = 0.32
#     # ----------------------------------------------
    
#     _, sure_fg = cv2.threshold(dist_transform, soglia_percentuale * dist_transform.max(), 255, 0)
#     sure_fg = np.uint8(sure_fg)
    
#     # RIMOSSO: sure_fg = cv2.morphologyEx(sure_fg, cv2.MORPH_OPEN, kernel)
#     # L'apertura morfologica distruggeva i "colli" delle bielle causandone il frazionamento.
    
#     # 5. Markers e Watershed
#     unknown = cv2.subtract(sure_bg, sure_fg)
#     _, markers = cv2.connectedComponents(sure_fg)
#     markers = markers + 1
#     markers[unknown == 255] = 0
    
#     # Esecuzione dell'algoritmo
#     markers = cv2.watershed(img_bgr, markers)
    
#     extracted_pieces = []
    
#     # 6. Estrazione Pezzi rigorosa
#     for marker_val in np.unique(markers):
#         # Escludiamo i marker di sistema (1 = background, -1 = confini del watershed)
#         if marker_val <= 1:
#             continue
            
#         mask_solid = np.zeros_like(gray, dtype=np.uint8)
#         mask_solid[markers == marker_val] = 255
        
#         # Filtro di robustezza: se il marker ha generato un'area minuscola (rumore), lo scartiamo.
#         # Avendo scalato x2, un'area minima di sicurezza è 1000 pixel.
#         if cv2.countNonZero(mask_solid) < 1000:
#             continue
            
#         mask_with_holes = cv2.bitwise_and(mask_solid, thresh)
        
#         # Estraiamo il contorno sul frammento reale
#         contours_ext, _ = cv2.findContours(mask_with_holes, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        
#         if contours_ext:
#             c = max(contours_ext, key=cv2.contourArea)
#             hull = cv2.convexHull(c)
            
#             M = cv2.moments(hull)
#             cx, cy = 0, 0
#             if M["m00"] != 0:
#                 cx = int(M["m10"] / M["m00"])
#                 cy = int(M["m01"] / M["m00"])
                
#             extracted_pieces.append({
#                 "contour": c,
#                 "hull": hull,
#                 "centroid": (cx, cy),
#                 "mask": mask_with_holes
#             })
            
#     return extracted_pieces, img_bgr, thresh, gray




# import cv2
# import numpy as np

# def process_single_image_watershed(img):
#     """
#     Riceve un'immagine originale, esegue il resize e applica l'algoritmo Watershed.
#     Se il Watershed fallisce (pezzo ancora troppo grande), applica il taglio chirurgico.
#     """
#     # 1. Resize (Fattore 3.0)
#     height, width = img.shape[:2]
#     scale_factor = 3.0 
#     new_width = int(width * scale_factor)
#     new_height = int(height * scale_factor)
#     img_resized = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
    
#     # 2. Binarizzazione INVERSA
#     if len(img_resized.shape) == 3:
#         gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
#         img_bgr = img_resized.copy()
#     else:
#         gray = img_resized.copy()
#         img_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    
#     # CLAHE per migliorare il contrasto locale
#     clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
#     gray = clahe.apply(gray)
#     _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
#     # 3. Riempimento Fori per la preparazione al Watershed
#     contours_all, hierarchy_all = cv2.findContours(thresh, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
#     thresh_filled = thresh.copy()
    
#     if hierarchy_all is not None:
#         for i, cnt in enumerate(contours_all):
#             if hierarchy_all[0][i][3] != -1: 
#                 cv2.drawContours(thresh_filled, [cnt], 0, 255, -1)
                
#     # 4. Preparazione per il Watershed
#     sure_bg = cv2.dilate(thresh_filled, np.ones((3,3), np.uint8), iterations=3)
#     dist_transform = cv2.distanceTransform(thresh_filled, cv2.DIST_L2, 5)
    
#     soglia_percentuale = 0.32
#     _, sure_fg = cv2.threshold(dist_transform, soglia_percentuale * dist_transform.max(), 255, 0)
#     sure_fg = np.uint8(sure_fg)
    
#     # 5. Markers e Watershed
#     unknown = cv2.subtract(sure_bg, sure_fg)
#     _, markers = cv2.connectedComponents(sure_fg)
#     markers = markers + 1
#     markers[unknown == 255] = 0
    
#     markers = cv2.watershed(img_bgr, markers)
    
#     extracted_pieces = []
    
#     # ATTENZIONE ALLA SOGLIA: Avendo scalato x3, l'area è 9 volte più grande (3^2 = 9)!
#     # Se una biella normale a scala 1:1 è ~3000 pixel, qui sarà ~27000.
#     AREA_MASSIMA_BIELLA_SINGOLA = 4200 
    
#     # 6. Estrazione Pezzi e PIANO B (Taglio Chirurgico)
#     for marker_val in np.unique(markers):
#         if marker_val <= 1:
#             continue
            
#         mask_solid = np.zeros_like(gray, dtype=np.uint8)
#         mask_solid[markers == marker_val] = 255
#         area_blocco = cv2.countNonZero(mask_solid)
        
#         # Filtro rumore
#         if area_blocco < 1000:
#             continue
            
#         # --- IL PIANO B: Taglio Chirurgico se il blocco è immenso ---
#         if area_blocco > AREA_MASSIMA_BIELLA_SINGOLA:
#             c_giant, _ = cv2.findContours(mask_solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#             if c_giant:
#                 hull = cv2.convexHull(c_giant[0], returnPoints=False)
#                 defects = cv2.convexityDefects(c_giant[0], hull)
                
#                 if defects is not None:
#                     # Ordina i difetti per profondità (cerchiamo le valli)
#                     defects = sorted(defects, key=lambda x: x[0][3], reverse=True)
#                     if len(defects) >= 2:
#                         p1 = tuple(c_giant[0][defects[0][0][2]][0])
#                         p2 = tuple(c_giant[0][defects[1][0][2]][0])
                        
#                         # Esegui il taglio: traccia una linea NERA spessa su mask_solid
#                         cv2.line(mask_solid, p1, p2, 0, thickness=5)
        
#         # Ora mask_solid potrebbe contenere un pezzo solo, oppure due pezzi separati dalla linea nera.
#         # Troviamo i contorni interni per estrarre i pezzi definitivi (uno o più).
#         final_contours, _ = cv2.findContours(mask_solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
#         for c in final_contours:
#             if cv2.contourArea(c) < 1000: continue # Ignora micro-frammenti del taglio
            
#             # Creiamo la maschera isolata per QUESTO singolo pezzo definitivo
#             single_piece_mask_solid = np.zeros_like(gray, dtype=np.uint8)
#             cv2.drawContours(single_piece_mask_solid, [c], -1, 255, -1)
            
#             # Svuotiamo i fori recuperandoli dall'immagine threshold originale
#             mask_with_holes = cv2.bitwise_and(single_piece_mask_solid, thresh)
            
#             # Calcoli geometrici
#             hull = cv2.convexHull(c)
#             M = cv2.moments(hull)
#             cx, cy = 0, 0
#             if M["m00"] != 0:
#                 cx = int(M["m10"] / M["m00"])
#                 cy = int(M["m01"] / M["m00"])
                
#             extracted_pieces.append({
#                 "contour": c,
#                 "hull": hull,
#                 "centroid": (cx, cy),
#                 "mask": mask_with_holes,
#                 "scale_factor": scale_factor # Utile da passare a find_A_or_B per riportare le misure in 1:1
#             })
            
#     return extracted_pieces, img_bgr, thresh, gray

# img = task2_data['TESI51.bmp']

# extracted_pieces, img_bgr, thresh, gray = process_single_image_watershed(img)


# for i, piece in enumerate(extracted_pieces):
#     print(f"Pezzetto {i+1}: Centroid = {piece['centroid']}, Contour Area = {cv2.contourArea(piece['contour'])}")
#     plt.imshow(extracted_pieces[i]['mask'], cmap='gray')
#     plt.show()

def plot_classification_results(images_dict, results_dict):
    num_images = len(images_dict)
    if num_images == 0: return
    
    cols = 3
    rows = (num_images + cols - 1) // cols 
    
    fig, axs = plt.subplots(rows, cols, figsize=(20, 6 * rows), squeeze=False)
    fig.suptitle('Risultati Classificazione (Tipo A e Tipo B)', fontsize=22, fontweight='bold', y=1.02)
    axs = axs.flatten()
    
    for i, (img_name, orig_img) in enumerate(images_dict.items()):
        img_color = cv2.cvtColor(orig_img, cv2.COLOR_GRAY2RGB)
        objects = results_dict.get(img_name, [])
        
        for obj in objects:
            lbl_type = obj['type']
            contour = obj['contour']
            holes = obj['holes_info']
            was_separated = obj['was_separated']
            
            if lbl_type == "A": color = (0, 255, 0)
            elif lbl_type == "B": color = (0, 100, 255)
            else: color = (255, 0, 0)
                
            cv2.drawContours(img_color, [contour], -1, color, 3)
            
            for hole in holes:
                center = hole['center']
                radius = int(hole['diameter'] / 2)
                cv2.circle(img_color, center, radius, (255, 255, 0), 2)
                cv2.circle(img_color, center, 3, (255, 0, 0), -1) 
                
            x, y, w, h = cv2.boundingRect(contour)
            testo = f"Tipo {lbl_type}" + (" (Separata)" if was_separated else "")
            
            (text_w, text_h), _ = cv2.getTextSize(testo, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.rectangle(img_color, (x, y - text_h - 10), (x + text_w, y), (0, 0, 0), -1)
            cv2.putText(img_color, testo, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            
        axs[i].imshow(img_color)
        axs[i].set_title(f"{img_name} - Trovate {len(objects)} bielle", fontsize=15)
        axs[i].axis('off')
        
    for j in range(i + 1, len(axs)): axs[j].axis('off')
    plt.tight_layout()
    plt.show()

def find_A_or_B_dict(images_dict):
    all_results = {}

    for img_name, gray_img in images_dict.items():
        _, thresh = cv2.threshold(gray_img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, hierarchy = cv2.findContours(thresh, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        found_objects = []

        if hierarchy is not None:
            hier = hierarchy[0]
            for i in range(len(contours)):
                area_contorno = cv2.contourArea(contours[i])
                
                if hier[i][3] == -1 and area_contorno > 500:
                    holes = 0
                    holes_data = []
                    child = hier[i][2]
                    
                    while child != -1:
                        if cv2.contourArea(contours[child]) > 50:
                            holes += 1
                            (x, y), radius = cv2.minEnclosingCircle(contours[child])
                            holes_data.append({"center": (int(x), int(y)), "diameter": round(radius * 2, 2)})
                        child = hier[child][0]

                    AREA_MASSIMA_SINGOLA_BIELLA = 18000 
                    
                    if area_contorno > AREA_MASSIMA_SINGOLA_BIELLA or holes > 2 or holes == 0:
                        label_type = "Unknown"
                    else:
                        label_type = "B" if holes == 2 else "A"

                    # --- GESTIONE OGGETTI ATTACCATI ---
                    if label_type == "Unknown":
                        x, y, w, h = cv2.boundingRect(contours[i])
                        margin = 15
                        x1, y1 = max(0, x - margin), max(0, y - margin)
                        x2, y2 = min(gray_img.shape[1], x + w + margin), min(gray_img.shape[0], y + h + margin)
                        
                        blob_crop = gray_img[y1:y2, x1:x2]
                        
                        # CHIAMATA ALLA FUNZIONE AGGIORNATA
                        extracted_pieces, thresh_3x = process_single_image_watershed(blob_crop)
                        
                        for piece in extracted_pieces:
                            piece_mask = piece["mask"]
                            piece_thresh = cv2.bitwise_and(thresh_3x, piece_mask)
                            piece_contours, piece_hierarchy = cv2.findContours(piece_thresh, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                            
                            if piece_hierarchy is not None:
                                p_hier = piece_hierarchy[0]
                                main_cnt_idx = -1
                                max_area = 0
                                for pc_idx in range(len(piece_contours)):
                                    if p_hier[pc_idx][3] == -1:
                                        area = cv2.contourArea(piece_contours[pc_idx])
                                        if area > max_area:
                                            max_area = area
                                            main_cnt_idx = pc_idx

                                # Area scalata x3: limite 500 * 9 = 4500
                                if main_cnt_idx != -1 and max_area > 4500:
                                    p_holes = 0
                                    p_holes_data = []
                                    p_child = p_hier[main_cnt_idx][2]
                                    
                                    while p_child != -1:
                                        # Area foro scalata x3: limite 50 * 9 = 450
                                        if cv2.contourArea(piece_contours[p_child]) > 450:
                                            p_holes += 1
                                            (px, py), pradius = cv2.minEnclosingCircle(piece_contours[p_child])
                                            p_holes_data.append({"center": (int(px), int(py)), "diameter": round(pradius * 2, 2)})
                                        p_child = p_hier[p_child][0]

                                    p_label_type = "B" if p_holes == 2 else "A" if p_holes == 1 else "Unknown"

                                    # --- TRASLAZIONE INVERSA E DE-SCALING (Divisione per 3.0) ---
                                    main_cnt_3x = piece_contours[main_cnt_idx]
                                    original_contour = np.zeros_like(main_cnt_3x)
                                    for pt_idx in range(len(main_cnt_3x)):
                                        original_contour[pt_idx][0][0] = int(main_cnt_3x[pt_idx][0][0] / 3.0) + x1
                                        original_contour[pt_idx][0][1] = int(main_cnt_3x[pt_idx][0][1] / 3.0) + y1

                                    original_holes_data = []
                                    for h_data in p_holes_data:
                                        hx = int(h_data["center"][0] / 3.0) + x1
                                        hy = int(h_data["center"][1] / 3.0) + y1
                                        hdiam = round(h_data["diameter"] / 3.0, 2)
                                        original_holes_data.append({"center": (hx, hy), "diameter": hdiam})

                                    found_objects.append({
                                        "contour": original_contour,
                                        "type": p_label_type,
                                        "holes_info": original_holes_data,
                                        "was_separated": True
                                    })
                    else:
                        # Oggetto normale non attaccato
                        found_objects.append({
                            "contour": contours[i],
                            "type": label_type,
                            "holes_info": holes_data,
                            "was_separated": False
                        })

        all_results[img_name] = found_objects

    return all_results

imgs_task2 = ['TESI44.bmp', 'TESI47.bmp', 'TESI48.bmp', 'TESI49.bmp',
                  'TESI50.bmp', 'TESI51.bmp', 'TESI90.bmp', 'TESI92.bmp', 'TESI98.bmp']

folder = r"C:\Users\matte\Desktop\IPCV-Project\Visual-Inspection-of-Connecting-Rods-Project\immagini-task2" 

# 1. Caricamento
task2_data = load_task_images(imgs_task2, folder)

# 2. Riconoscimento (Applica OTSU, Watershed e Tagli dove serve)
risultati_classificazione = find_A_or_B_dict(task2_data)

# 3. Plottaggio finale
plot_classification_results(task2_data, risultati_classificazione)

