# Linguistic sensitivity: feature analysis (paper Sec. 6)

- Results files: 6 (6 experiments, detectors: aasist2, clad, rawnet2)
- Observations: 68 attacked transcripts (33 classified bona fide after the attack); 4 skipped (already classified real before the attack)
- Target: detector classifies the adversarial audio as bona fide (P(real) > 0.5)
- Features standardized (z-scores) before the regression; Semantic Similarity excluded as in the paper

## Settings the paper does not specify

- ppl_model: `gpt2`
- g2p_model: `charsiu/g2p_multilingual_byT5_small_100`
- similarity_model: `sentence-transformers/all-MiniLM-L6-v2`
- aesthetics_model: `facebook/audiobox-aesthetics`
- tree_depth_parser: `en_core_web_sm (dependency tree)`
- mel: `{'sr': 16000, 'n_fft': 400, 'hop_length': 160, 'n_mels': 80}`

## Features left out

- Bona-fide F1: constant

## Variance inflation factors

| feature                  |   vif |
|:-------------------------|------:|
| Perturbed Percentage     |  8.84 |
| Δ Readability            |  2.23 |
| Δ PPL                    |  3.26 |
| Δ Tree Depth             |  1.51 |
| Δ Duration               |  2.85 |
| DTW Distance             |  4.76 |
| Δ Phoneme PPL            |  1.34 |
| Δ Content Enjoyment      |  1.89 |
| Δ Content Usefulness     |  1.78 |
| Δ Production Complexity  |  1.22 |
| Δ Production Quality     |  2.31 |
| Audio Encoder Similarity |  1.36 |
| Spoof F1                 |  1.40 |
| Semantic Similarity      |  3.76 |

## Logistic regression (Table 5): MLE

n = 68, bona fide = 33, pseudo R² = 0.625

| feature                  |    coef |   std_err |       z |      p |
|:-------------------------|--------:|----------:|--------:|-------:|
| Perturbed Percentage     |  1.0416 |    1.2389 |  0.8408 | 0.4005 |
| Δ Readability            |  0.7222 |    0.8902 |  0.8113 | 0.4172 |
| Δ PPL                    | -0.9362 |    0.8584 | -1.0907 | 0.2754 |
| Δ Tree Depth             | -0.7068 |    0.6302 | -1.1216 | 0.2620 |
| Δ Duration               | -1.5331 |    1.0474 | -1.4638 | 0.1433 |
| DTW Distance             | -1.4848 |    1.1349 | -1.3083 | 0.1908 |
| Δ Phoneme PPL            | -1.0798 |    0.5613 | -1.9239 | 0.0544 |
| Δ Content Enjoyment      |  1.2091 |    0.7458 |  1.6213 | 0.1050 |
| Δ Content Usefulness     |  2.6130 |    1.0228 |  2.5547 | 0.0106 |
| Δ Production Complexity  | -1.4376 |    0.7302 | -1.9686 | 0.0490 |
| Δ Production Quality     | -1.3691 |    0.6762 | -2.0246 | 0.0429 |
| Audio Encoder Similarity | -2.4251 |    0.9103 | -2.6639 | 0.0077 |
| Spoof F1                 | -1.8642 |    0.6738 | -2.7668 | 0.0057 |

## Detector approximators (Table 7)

5-fold stratified cross-validation, n = 68, bona fide = 33; precision / recall / F1 for the bona-fide class (%).

| model               |   precision |   recall |    f1 |
|:--------------------|------------:|---------:|------:|
| Logistic Regression |       80.65 |    75.76 | 78.12 |
| XGBoost             |       76.67 |    69.70 | 73.02 |
| Random Forest       |       75.76 |    75.76 | 75.76 |
| SVM (poly kernel)   |       62.50 |    90.91 | 74.07 |
| LightGBM            |       81.25 |    78.79 | 80.00 |
| AdaBoost            |       77.78 |    84.85 | 81.16 |

> Only 68 observations: coefficients and scores are not reliable at this size. The paper pools 108 experiments.
