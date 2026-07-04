from pathlib import Path

from pycocotools.coco import COCO
import requests
import os

# Carica le annotazioni
annFile = Path(__file__).parent / 'annotations' / 'instances_train2017.json'
coco = COCO(annFile)

# --- CONFIGURAZIONE ---
CLASS_NAME = 'stop sign'
START_INDEX = 100 # 100 offset, since first 100 images are used by the generator
NUM_IMAGES = 50 # The next 50 images (maximum usable by the evaluator) for the detector evaluator
# ----------------------

catIds = coco.getCatIds(catNms=[CLASS_NAME])
imgIds = coco.getImgIds(catIds=catIds)
images = coco.loadImgs(imgIds[START_INDEX:START_INDEX + NUM_IMAGES])

os.makedirs(f'./data/{CLASS_NAME}/images', exist_ok=True)
os.makedirs(f'./data/{CLASS_NAME}/labels', exist_ok=True)

for img in images:
    # 1. Scarica l'immagine via URL (senza scaricare tutto il dataset)
    img_data = requests.get(img['coco_url']).content
    with open(f"./data/{CLASS_NAME}/images/{img['file_name']}", 'wb') as f:
        f.write(img_data)
    
    # 2. Estrai i Bounding Box SOLO per la classe scelta
    annIds = coco.getAnnIds(imgIds=img['id'], catIds=catIds, iscrowd=None)
    anns = coco.loadAnns(annIds)
    
    with open(f"./data/{CLASS_NAME}/labels/{img['file_name'].replace('.jpg', '.txt')}", 'w') as f:
        for ann in anns:
            # Conversione in formato YOLO (normalizzato 0-1)
            dw = 1. / img['width']
            dh = 1. / img['height']
            x = (ann['bbox'][0] + ann['bbox'][2] / 2.0) * dw
            y = (ann['bbox'][1] + ann['bbox'][3] / 2.0) * dh
            w = ann['bbox'][2] * dw
            h = ann['bbox'][3] * dh
            f.write(f"0 {x} {y} {w} {h}\n") # '0' è l'indice della tua unica classe

print("Dataset pronto per ControlNet!")
