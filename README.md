# Sistem de Numărare și Estimare a Densității de Mulțimi

**Materia:** Analiza Conținutului Imaginilor (ACI)  
**Echipă:** Constantin Florin-George & Jugaru Cosmin-Alexandru  

Proiectul vizează estimarea numărului de persoane și generarea hărților de densitate (*Density Maps*) în imagini cu aglomerări mari, abordare în care metodele clasice de detecție bazate pe bounding boxes eșuează din cauza ocluziilor severe și a variațiilor mari de perspectivă.

---

## Metodologie și Set de Date

### Set de Date: ShanghaiTech
Proiectul utilizează benchmark-ul standard **ShanghaiTech** (Zhang et al., CVPR 2016):
- **Part A:** 482 imagini preluate de pe internet, reprezentând scene foarte dense (concerte, evenimente publice), cu rezoluții variate și variație mare de perspectivă.
- **Part B:** 716 imagini preluate din camere de supraveghere stradale din Shanghai, cu rezoluție fixă de $1024 \times 768$ și densitate moderată.

### Generarea Hărților de Densitate Ground-Truth
Fiecare adnotare punctuală $\mathbf{x}_i$ este reprezentată printr-o funcție Dirac convoluționată cu un kernel Gaussian normalizat:
- **Geometry-Adaptive Gaussian Kernel (Part A):** $\sigma_i = \beta \cdot \bar{d}_{k\text{NN}}$, cu $k = 3$ și $\beta = 0.3$.
- **Fixed Gaussian Kernel (Part B):** kernel Gaussian cu $\sigma = 15.0$ pixeli.
- **Conservarea masei:** fiecare kernel este re-normalizat pe suportul vizibil din imagine ($\sum_{x,y} D(x, y) = N$).

### Arhitectura CSRNet
Arhitectura implementată este **CSRNet** (*Congested Scene Recognition Network*, Li et al., CVPR 2018):
- **Front-end:** primele 10 straturi convoluționale VGG-16 pre-antrenate pe ImageNet (factor de scalare $1/8$).
- **Back-end:** 6 straturi de convoluții dilatate (*dilated convolutions*, `dilation=2`) urmate de o convoluție $1 \times 1$.

---

## Structura Proiectului

```text
CrowdCounting/
├── configs/
│   └── dataset_config.yaml          # Parametri date, kernel-uri și split-uri
├── notebooks/
│   ├── data_exploration.ipynb       # Verificare date & DataLoader PyTorch
│   └── train_csrnet_colab.ipynb     # Antrenare & evaluare CSRNet pe GPU în Colab
├── src/
│   ├── data/                        # Audit, curățare, hărți .h5, PyTorch Dataset
│   ├── models/
│   │   ├── csrnet.py                # Arhitectura CSRNet + inferență
│   │   ├── losses.py                # DensityMSELoss
│   │   ├── checkpoint.py            # Salvare/încărcare .pth
│   │   └── export.py                # Export & verificare ONNX
│   ├── training/
│   │   └── train_csrnet.py          # Script antrenare + validare + export ONNX
│   ├── evaluation/
│   │   ├── metrics.py               # MAE, MSE, RMSE, NAE, GAME
│   │   ├── baseline.py              # Predictori baseline (Mean, Median, Zero)
│   │   └── evaluate_model.py        # Evaluare test set + grafice comparative
│   └── ui/
│       ├── app.py                   # Interfață Streamlit
│       └── helpers.py
├── tests/                           # Teste unitare automate
└── requirements.txt
```

---

## Comenzi Rapide

### 1. Rulare Teste Automate
```bash
python -m unittest discover -s tests -v
```

### 2. Antrenare CSRNet (local sau Google Colab GPU)
```bash
# Part B (rezoluție fixă 1024x768)
python -m src.training.train_csrnet --part part_B --epochs 80 --batch-size 8

# Part A (rezoluții variabile -> folosește automat gradient accumulation)
python -m src.training.train_csrnet --part part_A --epochs 120 --batch-size 8
```

### 3. Evaluare pe Test Set & Grafice
```bash
python -m src.evaluation.evaluate_model --checkpoint checkpoints/part_B/csrnet_part_B_best.pth --part part_B
```

### 4. Interfață Streamlit
```bash
python -m streamlit run src/ui/app.py
```

---

## Referințe Bibliografice

1. Zhang, Y., Zhou, D., Chen, S., Gao, S., & Ma, Y. (2016). *Single-Image Crowd Counting via Multi-Column Convolutional Neural Network*. CVPR 2016.
2. Li, Y., Zhang, X., & Chen, D. (2018). *CSRNet: Dilated Convolutional Neural Networks for Understanding the Highly Congested Scenes*. CVPR 2018.
