# Sentiment Analysis of Emoji-Fused Reviews: Paper Implementation with MLflow

**Muhammad Ahsan Nadeem** (FA26-RAI-019)
MAI608/AIC530 Advanced Programming for Artificial Intelligence, Assignment 2
Department of Computer Science, COMSATS University Islamabad
Instructor: Dr. Muhammad Imran

---

## About this project

In this assignment I re-implemented the paper below, tracked every experiment in MLflow, and compared my results with the ones the authors report.

> Khan, A., Majumdar, D. & Mondal, B. (2025). *Sentiment analysis of emoji fused reviews using machine learning and BERT.* Scientific Reports, 15, 7538. https://doi.org/10.1038/s41598-025-92286-0

The paper asks a simple question: **do emojis help sentiment analysis?** The authors classify airline tweets as positive, negative or neutral in three different ways:

- **Variant I:** remove all emojis and emoticons, no data balancing
- **Variant II:** replace emojis with their names from an in-built emoji dictionary, then balance the classes with SMOTE
- **Variant III:** replace emojis with sentiment words from their own dictionary (EMOJIXT), then balance with SMOTE

Each variant is tested with four classic ML models (SVM, Logistic Regression, Random Forest, Multinomial Naive Bayes) and a fine-tuned BERT model.


I used one notebook per variant so each one can be read on its own, from loading the data to the final comparison with the paper. Every notebook ends with a markdown section where I discuss my observations.

## Dataset

**Twitter US Airline Sentiment**: 14,640 tweets about six US airlines, each labelled positive, negative or neutral.
Download: https://www.kaggle.com/crowdflower/twitter-airline-sentiment (not included in this repo).

The classes are imbalanced: 63% negative, 21% neutral, 16% positive. 845 tweets (about 6%) contain at least one emoji or emoticon. The paper reports 794.

## What I implemented

**Preprocessing** (following the paper): lowercasing, removing links, @mentions, digits and punctuation, NLTK tokenization, stop-word removal, lemmatization and stemming. Emojis are handled *before* cleaning, because emoticons like `:)` are made of punctuation and would otherwise be deleted.

**Emoji handling**
- Variant I: emojis and emoticons are deleted.
- Variant II: emojis are replaced with their official names from the `emoji` library (😂 → "face with tears of joy").
- Variant III: EMOJIXT is not public, so I built my own dictionary that maps 137 emojis to sentiment words (😂 → "funny laughing joy", 😡 → "angry furious"). It covers every emoji in the dataset.

**Features:** TF-IDF, and Word2Vec with 300 dimensions (CBOW). Both are fit on the training set only.

**Models**
- SVM (linear), Logistic Regression, Random Forest (100 trees), Multinomial Naive Bayes
- BERT-base-uncased, fine-tuned with the paper's settings: max length 80, batch size 16, 10 epochs, learning rate 3e-5, Adam optimizer

**Data split:** 80/20 for the ML models and 80/10/10 for BERT, the same as the paper. I used a fixed seed, so all three variants are tested on exactly the same tweets.

**Evaluation:** accuracy, plus precision, recall and F1 for each class. These are the metrics in the paper's Table 2.

## Experiment tracking with MLflow

All three notebooks log to one MLflow experiment, `Emoji-Sentiment-Airline-Tweets`, so the runs can be compared side by side.

For every run I logged:
- **Parameters:** variant, model, feature type, emoji handling, balancing method, and all model hyperparameters
- **Metrics:** accuracy, per-class precision/recall/F1, macro F1. For BERT also train/validation loss and accuracy for every epoch, which gives the training curves in the MLflow UI.
- **Artifacts:** confusion matrix, classification report, BERT training curves
- **The trained model itself** (scikit-learn or PyTorch)

In total there are 27 runs: 3 variants × (4 ML models × 2 feature types + BERT). The best run, **Variant III BERT (83.4%)**, is registered in the **MLflow Model Registry** as `airline-sentiment-best-model` (version 1).

![MLflow runs](<img width="1905" height="1029" alt="Screenshot 2026-12-04 233404" src="https://github.com/user-attachments/assets/e54fccc5-fe57-4a67-94ee-45159370339e" />)

## Results

### Accuracy of all models

| Model | Features | Variant I | Variant II | Variant III |
|---|---|---|---|---|
| SVM | TF-IDF | 78.0% | 75.7% | 76.2% |
| Logistic Regression | TF-IDF | **78.5%** | 77.0% | 76.7% |
| Random Forest | TF-IDF | 76.4% | 75.7% | 75.9% |
| Multinomial NB | TF-IDF | 69.6% | 76.4% | 75.8% |
| SVM | Word2Vec | 72.1% | 65.9% | 67.0% |
| Logistic Regression | Word2Vec | 70.9% | 63.6% | 65.2% |
| Random Forest | Word2Vec | 69.6% | 66.1% | 67.0% |
| Multinomial NB | Word2Vec | 57.9% | 53.5% | 57.5% |
| **BERT** | – | **83.3%** | **82.7%** | **83.4%** |

### Comparison with the paper (Table 2)

| Model | Paper I | Mine I | Paper II | Mine II | Paper III | Mine III |
|---|---|---|---|---|---|---|
| SVM | 72% | 78% | 74% | 76% | 74% | 76% |
| Logistic Regression | 73% | 78% | 75% | 77% | 75% | 77% |
| Random Forest | 73% | 76% | 85% | 76% | 85% | 76% |
| Multinomial NB | 67% | 70% | 81% | 76% | 80% | 76% |
| BERT | 85% | 83% | 91% | 83% | 92% | 83% |

(The ML rows use my TF-IDF results. The paper doesn't say which features its Table 2 is based on.)

## What I found

**What matches the paper**
- **BERT is the best model in every variant**, which is the paper's main conclusion.
- In **Variant I** my results are very close to the paper's. BERT is 83.3% vs 85%, and its per-class F1 scores are almost identical (0.76 / 0.90 / 0.69 vs 0.76 / 0.91 / 0.69). The ML models match or beat the paper.
- **SVM and Logistic Regression** stay within about 2 points of the paper in all three variants.
- Variants II and III give almost the same results, both in my runs and in the paper's.

**What doesn't match**
- The paper reports big jumps from Variant I to Variants II/III: Random Forest 73 → 85, Naive Bayes 67 → 81, BERT 85 → 92. I didn't get these. My Random Forest and BERT stayed flat, and only Naive Bayes improved (69.6 → 76.4).

**Why I think the numbers differ**
1. **SMOTE and possible data leakage.** This is the main reason, in my view. The paper applies SMOTE *before* preprocessing and never says it was limited to the training data. If synthetic samples are created before the train/test split, the test set ends up with samples made from training data, and accuracy goes up artificially. The pattern in the paper's own table supports this: the linear models barely change (+2 points), while Random Forest, which memorises its training data, jumps 12 points. Emoji handling can't explain a jump that size, because only 6% of tweets have emojis. In my implementation SMOTE runs after feature extraction and **only on the training set**, and the test set keeps its real class distribution.
2. **EMOJIXT isn't public**, so my Variant III dictionary is my own version of the same idea.
3. **BERT balancing:** SMOTE only works on number vectors and can't create new text, so for BERT I used random oversampling of the training tweets. The paper doesn't explain what it did here.
4. **Missing details:** the paper gives no random seed and no SVM/Random Forest hyperparameters, and doesn't say which features its Table 2 uses. Interestingly, my **Word2Vec** results for Variant I (70–72%) are closer to the paper's ML numbers than my TF-IDF results.

**Other observations**
- With SMOTE on the training data only, overall accuracy doesn't go up. What changes is the balance between classes: recall for positive and neutral tweets improves, and recall for negative tweets drops a little.
- TF-IDF beats Word2Vec for every ML model. Averaging word vectors over a short tweet loses too much information.
- **BERT overfits quickly.** Training accuracy reaches 99%, but validation loss starts rising after the first epoch. In Variant III the best epoch was epoch 1. That's why I kept the checkpoint with the best validation accuracy instead of the last epoch. The paper's 10 epochs are more than this dataset needs.

## Changes from the paper's method

| What | Paper | My implementation | Why |
|---|---|---|---|
| SMOTE timing | before preprocessing | after TF-IDF/Word2Vec, training set only | SMOTE needs numeric vectors, and applying it before the split leaks test data |
| BERT balancing | not explained | random oversampling (training set only) | SMOTE can't generate text |
| Emoji dictionary (Variant III) | EMOJIXT | my own dictionary (137 emojis) | EMOJIXT isn't publicly available |
| BERT input | not clearly stated | light cleaning only (links and mentions removed) | stemming and stop-word removal break sentences, and BERT needs full context |
| Word2Vec + Naive Bayes | not explained | features scaled to 0–1 with MinMaxScaler | Multinomial NB can't take negative values |
| SVM | kernel not stated | linear SVM (`LinearSVC`) | fast and standard for text features |
