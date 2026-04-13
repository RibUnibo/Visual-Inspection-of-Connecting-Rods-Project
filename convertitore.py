import json
import sys
import os

def convert_ipynb_to_py(ipynb_path, py_path=None):
    # Se non viene fornito un nome per il file di output, usa lo stesso nome con estensione .py
    if not py_path:
        py_path = os.path.splitext(ipynb_path)[0] + '.py'

    try:
        # Apri e leggi il file Jupyter Notebook (che è un JSON)
        with open(ipynb_path, 'r', encoding='utf-8') as f:
            notebook = json.load(f)
            
        # Apri il file Python in modalità scrittura
        with open(py_path, 'w', encoding='utf-8') as out_file:
            out_file.write("# Convertito automaticamente da Jupyter Notebook\n\n")
            
            # Itera attraverso tutte le celle del notebook
            for cell in notebook.get('cells', []):
                # Estrai solo le celle che contengono codice
                if cell.get('cell_type') == 'code':
                    source_lines = cell.get('source', [])
                    if source_lines:
                        # Scrivi le righe di codice nel file .py
                        for line in source_lines:
                            # Opzionale: commentare i "magic commands" di Jupyter (es. !pip install o %matplotlib)
                            if line.strip().startswith('!') or line.strip().startswith('%'):
                                out_file.write(f"# Rimosso magic command: {line}")
                            else:
                                out_file.write(line)
                        out_file.write('\n\n') # Aggiunge spazio tra una cella e l'altra
                        
        print(f"✅ Conversione completata con successo: {py_path}")
        
    except FileNotFoundError:
        print(f"❌ Errore: Il file '{ipynb_path}' non è stato trovato.")
    except Exception as e:
        print(f"❌ Errore durante la conversione: {e}")

if __name__ == "__main__":
    convert_ipynb_to_py("C:\\Users\\matte\\Desktop\\IPCV-Project\\Visual-Inspection-of-Connecting-Rods-Project\\Task_2\\Task2.ipynb")
        
