# Arabic Medical Question Classification

Routing Arabic medical questions to the right specialty, out of 10, by blending classical TF-IDF models with three fine-tuned Arabic BERT models.

**Validation: 0.8928 accuracy, 0.8757 macro-F1. Kaggle private leaderboard: 0.87794.**

Built for the fifth-year NLP practical assignment at FITE (2026), run as a private Kaggle competition.

## The problem

Patients write in a mix of formal and dialectal Arabic, with English drug names and numbers glued to words. The classes are also imbalanced: respiratory diseases make up only 2.8% of the training data, so macro-F1 is the main metric.

![Class distribution](images/class_distribution.png)

| Split | Questions |
|---|---|
| Train | 58,135 |
| Validation | 7,267 |
| Test | 7,267 |

## Approach

1. **Data audit:** merged 14 raw label spellings into 10 classes and resolved duplicate questions.
2. **Preprocessing study:** compared several Arabic normalization schemes with cross-validation.
3. **Classical models:**
   - `six`: equal soft vote of six LinearSVC and SGD models on word and character TF-IDF
   - `stack`: five base models under a HistGradientBoosting meta-model
4. **Transformers:** MARBERTv2, CAMeLBERT-mix and AraBERTv0.2-Twitter, fine-tuned for 3 epochs.
5. **Blending:** weighted average of the class probabilities from all five.

## Results

### Validation set

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Baseline (character TF-IDF + LinearSVC) | 0.8647 | 0.8437 |
| `six` | 0.8701 | 0.8505 |
| `stack` | 0.8746 | 0.8511 |
| CAMeLBERT-mix | 0.8777 | 0.8589 |
| MARBERTv2 | 0.8790 | 0.8604 |
| AraBERTv0.2-Twitter | 0.8839 | 0.8653 |
| Three BERT models, equal weights | 0.8874 | 0.8698 |
| **All five, tuned weights** | **0.8928** | **0.8757** |

Blend weights and the best epochs were chosen on this validation set, so the blend's score is slightly optimistic.

### Kaggle leaderboard

| Submission | Private | Public |
|---|---|---|
| **All five, equal weights (final)** | **0.87794** | 0.88358 |
| MARBERT + CAMeLBERT blend | 0.87675 | 0.88523 |

The notebook shows the tuned-weight blend. The final submission averaged the five models equally.

### Where it struggles

Blood diseases (F1 0.73) and general medicine (F1 0.78) are the hardest classes. Blood diseases have few examples, and general medicine overlaps with most other specialties. The matrix below is for the best single classical model, not the final blend.

![Confusion matrix of the best single classical model](images/confusion_matrix.png)

## Running it

```bash
pip install -r requirements.txt
```

Open `medical_question_classification.ipynb` with a GPU (the BERT models were trained on a Colab T4). The explanations inside are in Arabic.

The notebook needs the competition CSV files and the experiment log `experiments.csv`. Neither is included; the data belongs to a private competition.

## Team

Raqia Kiwan and [ Maysaa Alhaj Ali]
