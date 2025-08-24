#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Face Detection + Recognition (TensorFlow + MTCNN) — Single-File Project
======================================================================

Este script implementa um pipeline completo de **detecção** e **classificação** facial,
pronto para ser adicionado ao seu repositório no GitHub.

- Detecção de faces: MTCNN (pré-treinada)
- Classificação: TensorFlow/Keras com MobileNetV2 como extrator de features + head densa
- Treinamento a partir de um diretório organizado por classes (pessoas)
- Predição em uma imagem (desenha caixas e nomes)
- CLI com dois modos: `train` e `predict`

Estrutura esperada do dataset para treinamento
----------------------------------------------
dataset/
├── pessoa_1/
│   ├── img1.jpg
│   ├── img2.png
│   └── ...
├── pessoa_2/
│   ├── img1.jpg
│   └── ...
└── ...

Requisitos (instale com pip)
----------------------------
pip install tensorflow mtcnn opencv-python pillow numpy scikit-learn

Uso
---
# 1) Treinamento (gera models/face_classifier.keras e models/label_map.json)
python face_recognition_pipeline.py train \
  --dataset data/meu_dataset \
  --output_dir models \
  --epochs 10 \
  --batch_size 16

# 2) Predição em uma imagem (salva resultado com caixas/nome)
python face_recognition_pipeline.py predict \
  --image caminho/da/imagem.jpg \
  --weights models/face_classifier.keras \
  --labels models/label_map.json \
  --output saida.jpg

Observações
-----------
- Durante o treinamento, as imagens do dataset são **detectadas e recortadas** pela MTCNN;
  se nenhuma face for encontrada em uma imagem, ela é ignorada.
- Ajuste os hiperparâmetros conforme sua GPU/CPU.
- Para melhor qualidade, tente coletar ~20+ imagens por pessoa, com variações de iluminação e pose.

Autor: (coloque seu nome)
Licença: MIT
"""
import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from PIL import Image
from mtcnn.mtcnn import MTCNN

# TensorFlow / Keras
import tensorflow as tf
from tensorflow.keras.applications import mobilenet_v2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, Input
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.optimizers.legacy import Adam

# Utilidades
import cv2

# -------- Utilidades de IO e Paths --------

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def imread_rgb(path: str) -> np.ndarray:
    """Lê imagem em RGB (np.uint8)."""
    img = Image.open(path).convert('RGB')
    return np.array(img)

def imsave_rgb(path: str, array_rgb: np.ndarray):
    """Salva imagem RGB."""
    Image.fromarray(array_rgb).save(path)


# -------- Detecção de Faces (MTCNN) --------

@dataclass
class Face:
    box: Tuple[int, int, int, int]   # x, y, w, h
    prob: float


class FaceDetector:
    def __init__(self, min_face_size: int = 40):
        self.detector = MTCNN(min_face_size=min_face_size)

    def detect(self, image_rgb: np.ndarray, conf_threshold: float = 0.90) -> List[Face]:
        results = self.detector.detect_faces(image_rgb)
        faces: List[Face] = []
        H, W = image_rgb.shape[:2]
        for r in results:
            x, y, w, h = r.get('box', [0, 0, 0, 0])
            prob = r.get('confidence', 0.0)
            # Corrigir coordenadas negativas do MTCNN
            x = max(0, int(x)); y = max(0, int(y))
            w = max(1, int(w)); h = max(1, int(h))
            if prob >= conf_threshold and x < W and y < H:
                faces.append(Face((x, y, w, h), float(prob)))
        return faces

    @staticmethod
    def crop_face(image_rgb: np.ndarray, face: Face, margin: float = 0.20) -> np.ndarray:
        """Recorta a face com uma margem (percentual)."""
        x, y, w, h = face.box
        H, W = image_rgb.shape[:2]
        mx = int(w * margin)
        my = int(h * margin)
        x1 = max(0, x - mx)
        y1 = max(0, y - my)
        x2 = min(W, x + w + mx)
        y2 = min(H, y + h + my)
        crop = image_rgb[y1:y2, x1:x2]
        return crop


# -------- Classificador (MobileNetV2 + head) --------

def build_classifier(num_classes: int,
                     input_size: int = 224,
                     base_trainable: bool = False) -> Model:
    """Cria modelo: MobileNetV2 (ImageNet) + GAP + Dropout + Dense softmax."""
    inp = Input(shape=(input_size, input_size, 3))
    base = mobilenet_v2.MobileNetV2(include_top=False, weights='imagenet', input_tensor=inp)
    base.trainable = base_trainable

    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.2)(x)
    out = Dense(num_classes, activation='softmax')(x)
    model = Model(inputs=inp, outputs=out)
    model.compile(optimizer=Adam(learning_rate=1e-3),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def preprocess_face_for_mobilenet(face_rgb: np.ndarray, input_size: int = 224) -> np.ndarray:
    """Resize -> float32 -> preprocess_input (MobileNetV2)."""
    img = cv2.resize(face_rgb, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
    img = img.astype(np.float32)
    img = mobilenet_v2.preprocess_input(img)
    return img


# -------- Dataset Loader (com detecção e crop) --------

def list_image_files(root: str) -> List[str]:
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    files = []
    for dirpath, _, filenames in os.walk(root):
        for f in filenames:
            if os.path.splitext(f.lower())[1] in exts:
                files.append(os.path.join(dirpath, f))
    return files

def build_label_map(dataset_dir: str) -> Tuple[dict, dict]:
    """Retorna (name_to_id, id_to_name) com base em subpastas."""
    classes = sorted([d for d in os.listdir(dataset_dir)
                      if os.path.isdir(os.path.join(dataset_dir, d))])
    name_to_id = {name: idx for idx, name in enumerate(classes)}
    id_to_name = {idx: name for name, idx in name_to_id.items()}
    return name_to_id, id_to_name

def gather_faces_from_dataset(dataset_dir: str,
                              detector: FaceDetector,
                              conf_threshold: float = 0.90,
                              max_per_image: int = 1,
                              input_size: int = 224) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    Varre dataset_dir, detecta e recorta faces, retorna (X, y, id_to_name).
    Cada imagem pode contribuir com até `max_per_image` faces.
    """
    name_to_id, id_to_name = build_label_map(dataset_dir)
    X, y = [], []
    total_images = 0
    kept_images = 0

    for person_name in sorted(name_to_id.keys()):
        cls_dir = os.path.join(dataset_dir, person_name)
        files = list_image_files(cls_dir)
        for f in files:
            total_images += 1
            try:
                img = imread_rgb(f)
                faces = detector.detect(img, conf_threshold=conf_threshold)
                if not faces:
                    continue
                # ordena por probabilidade e usa as primeiras
                faces = sorted(faces, key=lambda z: z.prob, reverse=True)[:max_per_image]
                for face in faces:
                    crop = detector.crop_face(img, face, margin=0.20)
                    proc = preprocess_face_for_mobilenet(crop, input_size=input_size)
                    X.append(proc)
                    y.append(name_to_id[person_name])
                    kept_images += 1
            except Exception as e:
                print(f"[WARN] Falha ao processar {f}: {e}", file=sys.stderr)

    X = np.stack(X, axis=0) if X else np.zeros((0, input_size, input_size, 3), dtype=np.float32)
    y = np.array(y, dtype=np.int64) if y else np.zeros((0,), dtype=np.int64)

    print(f"[INFO] Imagens varridas: {total_images} | amostras de faces usadas: {kept_images}")
    return X, y, id_to_name


# -------- Treinamento --------

def train(args):
    ensure_dir(args.output_dir)
    print("[INFO] Iniciando treinamento...")
    detector = FaceDetector(min_face_size=args.min_face)

    X, y, id_to_name = gather_faces_from_dataset(
        dataset_dir=args.dataset,
        detector=detector,
        conf_threshold=args.det_thresh,
        max_per_image=args.max_per_image,
        input_size=args.input_size
    )

    if len(X) == 0:
        print("[ERRO] Nenhuma face foi coletada do dataset. Verifique o caminho e as imagens.")
        sys.exit(1)

    num_classes = len(set(y.tolist()))
    print(f"[INFO] Classes: {num_classes} | Amostras: {len(X)}")

    model = build_classifier(num_classes=num_classes,
                             input_size=args.input_size,
                             base_trainable=args.finetune)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(args.output_dir, 'face_classifier.keras'),
            monitor='val_accuracy',
            save_best_only=True)
    ]

    history = model.fit(
        X, y,
        validation_split=0.2,
        epochs=args.epochs,
        batch_size=args.batch_size,
        shuffle=True,
        callbacks=callbacks,
        verbose=1
    )

    # Salvar rótulos
    labels_path = os.path.join(args.output_dir, 'label_map.json')
    with open(labels_path, 'w', encoding='utf-8') as f:
        json.dump({str(i): name for i, name in id_to_name.items()}, f, ensure_ascii=False, indent=2)
    print(f"[INFO] Label map salvo em: {labels_path}")
    print("[INFO] Treinamento concluído.")

# -------- Predição --------

def draw_box_with_label(image_rgb: np.ndarray, box: Tuple[int, int, int, int],
                        label: str, prob: float):
    """Desenha bounding box e rótulo na imagem (in-place)."""
    x, y, w, h = box
    x2, y2 = x + w, y + h
    # Desenhar retângulo
    cv2.rectangle(image_rgb, (x, y), (x2, y2), (0, 255, 0), 2)
    # Caixa do texto
    text = f"{label} ({prob:.2f})"
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(image_rgb, (x, y - th - baseline - 6), (x + tw + 6, y), (0, 255, 0), -1)
    # Texto
    cv2.putText(image_rgb, text, (x + 3, y - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)

def load_labels(labels_path: str) -> dict:
    with open(labels_path, 'r', encoding='utf-8') as f:
        mapping = json.load(f)
    # keys eram strings de ints
    return {int(k): v for k, v in mapping.items()}

def predict(args):
    if not os.path.isfile(args.image):
        print(f"[ERRO] Imagem não encontrada: {args.image}")
        sys.exit(1)
    if not os.path.isfile(args.weights):
        print(f"[ERRO] Pesos não encontrados: {args.weights}")
        sys.exit(1)
    if not os.path.isfile(args.labels):
        print(f"[ERRO] Label map não encontrado: {args.labels}")
        sys.exit(1)

    print("[INFO] Carregando modelo e rótulos...")
    model = load_model(args.weights, compile=False)
    id_to_name = load_labels(args.labels)

    detector = FaceDetector(min_face_size=args.min_face)

    img = imread_rgb(args.image)
    faces = detector.detect(img, conf_threshold=args.det_thresh)

    if not faces:
        print("[INFO] Nenhuma face detectada.")
    else:
        print(f"[INFO] Faces detectadas: {len(faces)}")

    for face in faces:
        crop = detector.crop_face(img, face, margin=0.20)
        proc = preprocess_face_for_mobilenet(crop, input_size=args.input_size)
        x = np.expand_dims(proc, axis=0)
        probs = model.predict(x, verbose=0)[0]
        cls_id = int(np.argmax(probs))
        cls_name = id_to_name.get(cls_id, f"id_{cls_id}")
        cls_prob = float(probs[cls_id])
        draw_box_with_label(img, face.box, cls_name, cls_prob)

    # Converter para BGR para salvar com cv2, ou usar PIL direto (ficamos no RGB e salvamos com PIL)
    out_path = args.output if args.output else auto_output_path(args.image)
    imsave_rgb(out_path, img)
    print(f"[INFO] Resultado salvo em: {out_path}")


def auto_output_path(image_path: str) -> str:
    base, ext = os.path.splitext(image_path)
    return f"{base}_pred{ext or '.jpg'}"


# -------- CLI --------

def build_argparser():
    p = argparse.ArgumentParser(
        description="Face Detection + Recognition (TensorFlow + MTCNN) — Single-File Project"
    )
    sub = p.add_subparsers(dest='command', required=True)

    # Treinamento
    p_train = sub.add_parser('train', help='Treina o classificador com imagens organizadas por pastas.')
    p_train.add_argument('--dataset', type=str, required=True, help='Diretório do dataset (pastas por pessoa).')
    p_train.add_argument('--output_dir', type=str, default='models', help='Onde salvar pesos e labels.')
    p_train.add_argument('--epochs', type=int, default=10)
    p_train.add_argument('--batch_size', type=int, default=16)
    p_train.add_argument('--input_size', type=int, default=224, help='Tamanho de entrada da MobileNetV2.')
    p_train.add_argument('--min_face', type=int, default=40, help='Tamanho mínimo de face para MTCNN.')
    p_train.add_argument('--det_thresh', type=float, default=0.90, help='Confiança mínima para aceitar detecções.')
    p_train.add_argument('--max_per_image', type=int, default=1, help='Faces por imagem durante coleta do dataset.')
    p_train.add_argument('--finetune', action='store_true', help='Descongela a base MobileNetV2 para fine-tuning.')

    # Predição
    p_pred = sub.add_parser('predict', help='Detecta e reconhece faces em uma imagem.')
    p_pred.add_argument('--image', type=str, required=True, help='Caminho da imagem de entrada.')
    p_pred.add_argument('--weights', type=str, required=True, help='Caminho do arquivo .keras treinado.')
    p_pred.add_argument('--labels', type=str, required=True, help='Caminho do label_map.json.')
    p_pred.add_argument('--output', type=str, default=None, help='Caminho do arquivo de saída com boxes e nomes.')
    p_pred.add_argument('--input_size', type=int, default=224)
    p_pred.add_argument('--min_face', type=int, default=40)
    p_pred.add_argument('--det_thresh', type=float, default=0.90)

    return p

def main():
    args = build_argparser().parse_args()
    t0 = time.time()
    if args.command == 'train':
        train(args)
    elif args.command == 'predict':
        predict(args)
    else:
        raise ValueError("Comando inválido. Use 'train' ou 'predict'.")
    dt = time.time() - t0
    print(f"[INFO] Tempo total: {dt:.2f}s")

if __name__ == '__main__':
    main()
