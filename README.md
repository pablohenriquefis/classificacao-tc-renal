# Classificação Binária de Cortes Axiais de TC Renal (Saudável vs. Não Saudável)

Pipeline completo em **PyTorch** para curadoria sem vazamento de dados (*zero data leakage*), aumento de dados e classificação binária de cortes axiais de tomografia computadorizada (TC) renal (**Saudável** vs. **Não Saudável**).

Desenvolvi este projeto em colaboração com minha equipe para a **Fase 3** da disciplina **Estudo Orientado II: Técnicas Avançadas em Classificação de Imagens Médicas**, no Programa de Pós-Graduação em Engenharia Biomédica (**PPGEB/UFU**), sob orientação do **Prof. Dr. Pedro Cunha Carneiro**.

### Destaques do Projeto
- **Curadoria rigorosa por pseudo-exame:** deduplicação por hash MD5, agrupamento de cortes por correlação de Pearson e remoção auditada de cortes não-axiais para eliminar vazamento entre treino, validação e teste.
- **Pré-processamento voltado a imagens médicas:** padronização geométrica (`PadToSquare` em `256x256`) combinada a filtragem bilateral 8-bit e equalização adaptativa (**CLAHE**).
- **Estudo de ablação e desbalanceamento:** avaliação sistemática de estratégias de *data augmentation* (geométricas, intensidade/ruído, Mixup/CutMix) e mitigação de desbalanceamento (*Class Weights*, *Focal Loss* e *WeightedRandomSampler*), elevando o **AUC-ROC de 0,6961 para 0,8949** e a **sensibilidade em tumores de 0,49% para 45,32%**.

---

## 1. Base de Dados e Curadoria Sem Vazamento

- **Base:** [CT KIDNEY DATASET: Normal-Cyst-Tumor and Stone](https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone) (Islam et al., 2022)
- **Licença:** Creative Commons Attribution 4.0 (CC BY 4.0)
- **Etapas executadas em `src/prepare_data.py` (`SEED = 42`):**
  1. Partindo de **12.446** imagens brutas, removemos **517 duplicatas exatas (MD5)**, restando **11.929** imagens únicas.
  2. Reconstruímos **204 pseudo-exames** via correlação de Pearson em miniaturas `64x64` (`tau = 0,95`) e componentes conexos.
  3. Removemos de forma auditada **97 grupos não-axiais** (4.594 cortes), preservando **7.335 cortes axiais** distribuídos em **107 pseudo-exames** independentes.
  4. Realizamos a divisão estratificada por pseudo-exame (zero vazamento): **Treino** com 5.129 imagens (69,93%; 73 exames), **Validação** com 1.103 imagens (15,04%; 17 exames) e **Teste** com 1.103 imagens (15,04%; 17 exames).
  5. Definimos o rótulo binário como `0 = Saudável` (Normal) e `1 = Não Saudável` (Cyst, Tumor e Stone), padronizado em `256x256` com `PadToSquare`.

---

## 2. Estrutura do Repositório

```text
classificacao-tc-renal/
├── data/
│   └── splits.csv                          # Partição oficial 70/15/15 sem vazamento (caminhos relativos)
├── src/
│   ├── prepare_data.py                     # Deduplicação MD5, pseudo-exames, filtro axial e split
│   ├── dataset.py                          # Dataset PyTorch, PadToSquare, sementes e DataLoaders
│   ├── augmentations.py                    # Bilateral 8-bit + CLAHE, geométrica, intensidade/ruído, Mixup/CutMix
│   ├── model.py                            # ResNet-50 / EfficientNet-B0 com Transfer Learning (ImageNet)
│   ├── imbalance.py                        # Class Weights, Focal Loss, WeightedRandomSampler (binário e subclasse)
│   ├── metrics.py                          # Métricas binárias, sensibilidade por subtipo, matriz de confusão e ROC
│   └── train.py                            # Loop de treinamento (AMP, warm-up, ReduceLROnPlateau e Early Stopping)
├── reports/
│   ├── eda_plots/                          # Gráficos da análise exploratória e exemplos de augmentation (300 DPI)
│   ├── resultados_ablacao/                 # Logs, curvas, matrizes de confusão e ROC da ablação de augmentation
│   ├── resultados_desbalanceamento/        # Logs, curvas, matrizes de confusão e ROC das estratégias de desbalanceamento
│   ├── 05_comparacao_experimentos.png      # Gráfico comparativo consolidado dos experimentos
│   └── 07_melhor_modelo_cm_roc.png         # Matriz de confusão e curva ROC do melhor modelo
├── requirements.txt
├── .gitignore
└── README.md