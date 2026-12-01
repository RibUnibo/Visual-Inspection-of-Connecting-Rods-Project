import cv2
import math
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# CLASSE ROD (Integrata per rendere lo script standalone)
# ==========================================
class Rod:
    def __init__(self):
        self.barycenter = (0, 0)
        self.type = "Unknown"
        self.holes = []
        self.orientation = 0.0
        self.length = 0.0
        self.width = 0.0
        self.width_b = 0.0

    def assign_holes(self, diameter, center):
        self.holes.append({"diameter": diameter, "center": center})

# ==========================================
# COSTANTI E VARIABILI GLOBALI
# ==========================================
TYPE_OF_ROD = {1: "A", 2: "B"}
THRESHOLD_CIRCULARITY = 1.16
THRESHOLD_AREA = 6000

# ==========================================
# FUNZIONI DI ELABORAZIONE
# ==========================================
def process_single_image(image_path):
    """
    Pipeline completa per l'elaborazione di una singola immagine.
    Gestisce il distacco delle bielle a contatto e mostra i subplot finali.
    """
    # 1. Caricamento Immagine
    img = cv2.imread(image_path)
    if img is None:
        print(f"Errore: Impossibile caricare l'immagine da {image_path}")
        return
    
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 2. Filtraggio e Binarizzazione
    # Usiamo un median blur leggero prima del threshold per mitigare la polvere di ferro
    img_filtered = cv2.medianBlur(img_gray, 3)
    _, thresh = cv2.threshold(img_filtered, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    
    # 3. Separazione bielle a contatto (Convexity Defects)
    # Lavoriamo su una copia per non sporcare il threshold originale
    detached_bin = thresh.copy()
    detached_bin = detach_components(detached_bin)
    
    # 4. Etichettatura Componenti Connesse e Analisi
    # Troviamo gli oggetti separati
    retval, labels, stats, centroids = cv2.connectedComponentsWithStats(detached_bin, connectivity=8)
    
    rod_list = []
    # Creiamo un'immagine a colori per visualizzare i risultati finali
    final_output = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    
    # Analizziamo ogni blob trovato (ignorando lo sfondo 0)
    for i in range(1, retval):
        # Estraiamo la singola componente
        component_mask = np.zeros_like(detached_bin)
        component_mask[labels == i] = 255
        
        # Verifichiamo se è una biella o un distrattore
        is_valid, current_rod = check_and_create_rod(component_mask)
        
        if is_valid:
            current_rod.barycenter = centroids[i]
            rod_list.append(current_rod)
            
            # Disegniamo i risultati sull'immagine finale
            color = (0, 255, 0) if current_rod.type == "A" else (255, 0, 0)
            
            # Troviamo i contorni per disegnare il bounding box
            contours, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                x, y, w, h = cv2.boundingRect(contours[0])
                cv2.rectangle(final_output, (x, y), (x + w, y + h), color, 2)
                cv2.putText(final_output, f"Type {current_rod.type}", (x, y - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    # 5. Visualizzazione Subplots
    plot_pipeline_steps(img_gray, thresh, detached_bin, final_output)


def detach_components(bin_image):
    """
    Usa i Convexity Defects per trovare i punti di contatto e "tagliarli" con una linea nera.
    """
    max_iterations = 10 # Sicurezza per evitare loop infiniti
    iteration = 0
    
    while iteration < max_iterations:
        contours, _ = cv2.findContours(bin_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        found_touching = False
        
        for cnt in contours:
            # Se l'area supera la soglia, assumiamo siano bielle attaccate
            if cv2.contourArea(cnt) > THRESHOLD_AREA:
                found_touching = True
                
                hull = cv2.convexHull(cnt, returnPoints=False)
                defects = cv2.convexityDefects(cnt, hull)
                
                if defects is not None:
                    far_list = []
                    for i in range(defects.shape[0]):
                        s, e, f, d = defects[i, 0]
                        far = tuple(cnt[f][0])
                        far_list.append([far, d / 256.0])
                    
                    # Ordiniamo per profondità del difetto (i più profondi sono i punti di contatto)
                    far_list = sorted(far_list, key=lambda x: x[1])
                    
                    if len(far_list) >= 2:
                        start_far = far_list[-1][0]
                        end_far = far_list[-2][0]
                        dist_far = math.sqrt((start_far[0] - end_far[0]) ** 2 + (start_far[1] - end_far[1]) ** 2)
                        
                        # Logica originale di check distanza
                        if dist_far > 30 and len(far_list) >= 3:
                            end_far = far_list[-3][0]
                            dist_far = math.sqrt((start_far[0] - end_far[0]) ** 2 + (start_far[1] - end_far[1]) ** 2)
                            if dist_far > 30 and len(far_list) >= 4:
                                end_far = far_list[-4][0]
                        
                        # Taglio: Disegna una linea nera spessa 3 pixel per separare le bielle
                        cv2.line(bin_image, start_far, end_far, (0, 0, 0), 1)
        
        if not found_touching:
            break
            
        iteration += 1
        
    return bin_image


def check_and_create_rod(component_mask):
    """
    Filtra i distrattori (viti/rondelle) e conta i fori per classificare la biella.
    Ritorna (True, Rod_Object) se è valida, (False, None) se è un distrattore.
    """
    contours, hierarchy = cv2.findContours(component_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    
    if hierarchy is None or len(contours) == 0:
        return False, None

    # Filtraggio Viti (nessun foro)
    if hierarchy.shape[1] == 1:
        return False, None

    # Trova il contorno esterno (parent = -1)
    external_idx = 0
    for i in range(len(contours)):
        if hierarchy[0][i][3] == -1:
            external_idx = i
            break

    perimeter = cv2.arcLength(contours[external_idx], True)
    area = cv2.contourArea(contours[external_idx], False)
    
    if area == 0: return False, None
    
    # Filtraggio Rondelle (circolarità vicina a 1)
    circularity = (perimeter ** 2) / (area * 4 * math.pi)
    if circularity < THRESHOLD_CIRCULARITY:
        return False, None

    # Creazione oggetto Rod
    new_rod = Rod()
    number_of_holes = 0
    
    # Contiamo solo i fori validi (children del contorno esterno)
    for i in range(len(contours)):
        if hierarchy[0][i][3] == external_idx:
            # Filtro per evitare micro-rumori identificati come fori
            if cv2.contourArea(contours[i]) > 50:
                number_of_holes += 1
                moment = cv2.moments(contours[i])
                if moment["m00"] != 0:
                    cx = moment["m10"] / moment["m00"]
                    cy = moment["m01"] / moment["m00"]
                    diameter = cv2.arcLength(contours[i], True) / math.pi
                    new_rod.assign_holes(diameter, (cx, cy))

    # Classificazione
    if number_of_holes in TYPE_OF_ROD:
        new_rod.type = TYPE_OF_ROD[number_of_holes]
    else:
        new_rod.type = f"Unknown ({number_of_holes} holes)"

    return True, new_rod


def plot_pipeline_steps(original, thresh, detached, final):
    """
    Crea una griglia 2x2 per visualizzare tutti i passaggi dell'algoritmo.
    """
    plt.figure(figsize=(14, 10))
    
    plt.subplot(2, 2, 1)
    plt.title("1. Immagine Originale")
    plt.imshow(original, cmap='gray')
    plt.axis('off')
    
    plt.subplot(2, 2, 2)
    plt.title("2. Binarizzazione (Otsu)")
    plt.imshow(thresh, cmap='gray')
    plt.axis('off')
    
    plt.subplot(2, 2, 3)
    plt.title("3. Bielle Separate (Convexity Defects)")
    plt.imshow(detached, cmap='gray')
    plt.axis('off')
    
    plt.subplot(2, 2, 4)
    plt.title("4. Analisi e Classificazione Finale")
    plt.imshow(cv2.cvtColor(final, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

# ==========================================
# AVVIO DELLO SCRIPT
# ==========================================
if __name__ == '__main__':
    # Sostituisci questo percorso con quello della tua immagine (es. TESI51.BMP)
    percorso_immagine = r"C:\Users\matte\Desktop\IPCV-Project\Visual-Inspection-of-Connecting-Rods-Project\immagini-task2\TESI50.BMP"
    process_single_image(percorso_immagine)