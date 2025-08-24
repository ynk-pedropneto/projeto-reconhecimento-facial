# Face Recognition Pipeline (TensorFlow + MTCNN)

Este projeto implementa um sistema de **detecção** e **reconhecimento facial**, pronto para ser utilizado como entrega de curso ou como base para projetos futuros.

## Funcionalidades
- **Detecção de faces** utilizando [MTCNN](https://github.com/ipazc/mtcnn).
- **Classificação de faces** com TensorFlow/Keras (MobileNetV2 pré-treinada no ImageNet).
- **Pipeline completo** para:
  - Treinamento de um classificador com dataset organizado por pastas (uma pasta por pessoa).
  - Predição em imagens, desenhando caixas e nomes reconhecidos.
- Script único (`face_recognition_pipeline.py`) com interface de linha de comando (CLI).

## Estrutura esperada do dataset para treinamento
```
dataset/
├── pessoa_1/
│   ├── img1.jpg
│   ├── img2.png
│   └── ...
├── pessoa_2/
│   ├── img1.jpg
│   └── ...
└── ...
```

## Instalação
Clone este repositório e instale as dependências:
```bash
pip install -r requirements.txt
```

## Uso

### Treinamento
Gera um classificador salvo em `models/face_classifier.keras` e o mapa de rótulos `models/label_map.json`:
```bash
python face_recognition_pipeline.py train   --dataset dataset   --output_dir models   --epochs 10   --batch_size 16
```

### Predição
Detecta e reconhece faces em uma imagem, salvando o resultado com caixas e nomes:
```bash
python face_recognition_pipeline.py predict   --image exemplo.jpg   --weights models/face_classifier.keras   --labels models/label_map.json   --output saida.jpg
```

## Dependências
- TensorFlow
- MTCNN
- OpenCV
- Pillow
- NumPy
- Scikit-learn

## Licença
MIT — uso livre para estudos e projetos pessoais.
