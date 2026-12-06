# Replication vs paper (Tables A4-A6)

- Cells run: 120 (per configuration: fixed 60, paper 60); transcripts per cell: [5, 10] (paper: up to 1,439)
- COS: recomputed with USE (as in the paper)
- Paper means below are over the same detector/voice/attack cells that were run.
- With ~10 transcripts per cell a single cell's ASR is very noisy (95% CI about ±30 points); the per-detector and per-attack means pool 16-20 cells.

## By detector

| config   | detector   |   cells |    OC |   paper_OC |   ASR |   paper_ASR |   pooled_ASR |   COS |   paper_COS |
|:---------|:-----------|--------:|------:|-----------:|------:|------------:|-------------:|------:|------------:|
| fixed    | AASIST2    |      20 |  86.0 |       91.7 |  51.2 |        62.0 |         50.7 |  87.4 |        91.3 |
| fixed    | CLAD       |      20 |  96.0 |       93.9 |  32.6 |        61.2 |         34.9 |  88.9 |        92.1 |
| fixed    | RAWNET2    |      20 | 100.0 |       95.0 |   3.0 |        27.3 |          2.8 |  83.3 |        90.5 |
| paper    | AASIST2    |      20 |  84.0 |       91.7 |  73.2 |        62.0 |         70.4 |  89.0 |        91.3 |
| paper    | CLAD       |      20 | 100.0 |       93.9 |  20.5 |        61.2 |         12.8 |  87.3 |        92.1 |
| paper    | RAWNET2    |      20 |  86.0 |       95.0 |  51.1 |        27.3 |         40.9 |  87.6 |        90.5 |

## By attack

| config   | attack     |   cells |   OC |   paper_OC |   ASR |   paper_ASR |   pooled_ASR |   COS |   paper_COS |
|:---------|:-----------|--------:|-----:|-----------:|------:|------------:|-------------:|------:|------------:|
| fixed    | BAE        |      15 | 94.0 |       94.6 |  28.1 |        45.7 |         27.8 |  88.6 |        91.9 |
| fixed    | BertAttack |      15 | 94.0 |       94.6 |  24.0 |        54.4 |         23.8 |  89.9 |        92.0 |
| fixed    | PWWS       |      15 | 94.0 |       90.2 |  25.4 |        39.8 |         24.6 |  90.0 |        93.8 |
| fixed    | TextFooler |      15 | 94.0 |       94.6 |  38.2 |        60.8 |         36.5 |  83.5 |        87.6 |
| paper    | BAE        |      15 | 90.0 |       94.6 |  45.9 |        45.7 |         37.1 |  89.1 |        91.9 |
| paper    | BertAttack |      15 | 90.0 |       94.6 |  46.1 |        54.4 |         37.1 |  88.3 |        92.0 |
| paper    | PWWS       |      15 | 90.0 |       90.2 |  44.0 |        39.8 |         35.5 |  91.9 |        93.8 |
| paper    | TextFooler |      15 | 90.0 |       94.6 |  57.0 |        60.8 |         49.2 |  84.0 |        87.6 |

## By voice

| config   | voice           |   cells |    OC |   paper_OC |   ASR |   paper_ASR |   pooled_ASR |   COS |   paper_COS |
|:---------|:----------------|--------:|------:|-----------:|------:|------------:|-------------:|------:|------------:|
| fixed    | American Female |      12 |  93.3 |       91.2 |  46.9 |        69.0 |         45.5 |  88.0 |        92.1 |
| fixed    | American Male   |      12 |  90.0 |       91.2 |  35.6 |        38.2 |         33.3 |  88.3 |        90.5 |
| fixed    | British Female  |      12 |  86.7 |       94.2 |  37.8 |        47.2 |         30.8 |  87.1 |        90.7 |
| fixed    | British Male    |      12 | 100.0 |       97.3 |  14.2 |        37.9 |         14.2 |  88.7 |        90.6 |
| fixed    | F5 Male         |      12 | 100.0 |       93.7 |  10.0 |        58.5 |         10.0 |  84.4 |        92.7 |
| paper    | American Female |      12 |  96.7 |       91.2 |  56.8 |        69.0 |         56.0 |  86.3 |        92.1 |
| paper    | American Male   |      12 |  93.3 |       91.2 |  21.9 |        38.2 |         18.8 |  86.1 |        90.5 |
| paper    | British Female  |      12 |  90.0 |       94.2 |  44.0 |        47.2 |         39.8 |  86.7 |        90.7 |
| paper    | British Male    |      12 |  96.7 |       97.3 |  24.0 |        37.9 |         23.3 |  86.6 |        90.6 |
| paper    | F5 Male         |      12 |  73.3 |       93.7 |  94.6 |        58.5 |         93.2 |  92.7 |        92.7 |

## Agreement with the paper's cell ranking

- fixed: 60 cells, Spearman ρ(ASR, paper ASR) = 0.38, mean |ASR − paper| = 28.2 points, mean ASR − paper = -21.3 points
- paper: 60 cells, Spearman ρ(ASR, paper ASR) = 0.39, mean |ASR − paper| = 29.1 points, mean ASR − paper = -1.9 points

## All cells

| config   | detector   | voice           | attack     |   n |    OC |   paper_OC |   ASR |   paper_ASR |   dASR |   COS |   paper_COS |
|:---------|:-----------|:----------------|:-----------|----:|------:|-----------:|------:|------------:|-------:|------:|------------:|
| fixed    | AASIST2    | American Female | BAE        |  10 |  90.0 |       92.2 |  77.8 |        59.5 |   18.3 |  86.7 |        91.7 |
| fixed    | AASIST2    | American Female | BertAttack |  10 |  90.0 |       92.2 |  77.8 |        70.8 |    7.0 |  88.9 |        92.3 |
| fixed    | AASIST2    | American Female | PWWS       |  10 |  90.0 |       92.2 |  66.7 |        43.1 |   23.6 |  91.0 |        92.6 |
| fixed    | AASIST2    | American Female | TextFooler |  10 |  90.0 |       92.2 |  77.8 |        84.9 |   -7.1 |  86.3 |        87.4 |
| fixed    | AASIST2    | American Male   | BAE        |  10 |  80.0 |       90.4 |  50.0 |        55.4 |   -5.4 |  88.6 |        92.3 |
| fixed    | AASIST2    | American Male   | BertAttack |  10 |  80.0 |       90.4 |  75.0 |        60.5 |   14.5 |  89.4 |        92.0 |
| fixed    | AASIST2    | American Male   | PWWS       |  10 |  80.0 |       90.4 |  62.5 |        35.2 |   27.3 |  88.2 |        93.1 |
| fixed    | AASIST2    | American Male   | TextFooler |  10 |  80.0 |       90.4 |  62.5 |        81.0 |  -18.5 |  86.0 |        87.0 |
| fixed    | AASIST2    | British Female  | BAE        |  10 |  60.0 |       92.4 |  83.3 |        57.6 |   25.7 |  89.4 |        92.2 |
| fixed    | AASIST2    | British Female  | BertAttack |  10 |  60.0 |       92.4 |  66.7 |        75.7 |   -9.0 |  87.9 |        92.1 |
| fixed    | AASIST2    | British Female  | PWWS       |  10 |  60.0 |       92.4 |  83.3 |        48.5 |   34.8 |  86.6 |        93.2 |
| fixed    | AASIST2    | British Female  | TextFooler |  10 |  60.0 |       92.4 | 100.0 |        86.5 |   13.5 |  86.0 |        87.8 |
| fixed    | AASIST2    | British Male    | BAE        |  10 | 100.0 |       95.1 |  20.0 |        56.0 |  -36.0 |  90.4 |        91.5 |
| fixed    | AASIST2    | British Male    | BertAttack |  10 | 100.0 |       95.1 |   0.0 |        64.4 |  -64.4 | nan   |        91.4 |
| fixed    | AASIST2    | British Male    | PWWS       |  10 | 100.0 |       95.1 |  10.0 |        34.8 |  -24.8 |  85.5 |        92.3 |
| fixed    | AASIST2    | British Male    | TextFooler |  10 | 100.0 |       95.1 |  30.0 |        77.0 |  -47.0 |  77.8 |        86.9 |
| fixed    | AASIST2    | F5 Male         | BAE        |   5 | 100.0 |       88.5 |  20.0 |        62.8 |  -42.8 |  90.8 |        92.8 |
| fixed    | AASIST2    | F5 Male         | BertAttack |   5 | 100.0 |       88.5 |   0.0 |        69.0 |  -69.0 | nan   |        93.6 |
| fixed    | AASIST2    | F5 Male         | PWWS       |   5 | 100.0 |       88.5 |  20.0 |        53.1 |  -33.1 |  93.1 |        94.4 |
| fixed    | AASIST2    | F5 Male         | TextFooler |   5 | 100.0 |       88.5 |  40.0 |        64.0 |  -24.0 |  80.7 |        90.3 |
| fixed    | CLAD       | American Female | BAE        |  10 |  90.0 |       98.3 |  55.6 |        61.4 |   -5.8 |  91.5 |        92.3 |
| fixed    | CLAD       | American Female | BertAttack |  10 |  90.0 |       98.3 |  55.6 |        72.2 |  -16.6 |  89.1 |        92.8 |
| fixed    | CLAD       | American Female | PWWS       |  10 |  90.0 |       98.3 |  55.6 |        51.2 |    4.4 |  90.7 |        93.8 |
| fixed    | CLAD       | American Female | TextFooler |  10 |  90.0 |       98.3 |  66.7 |        82.6 |  -15.9 |  88.4 |        89.7 |
| fixed    | CLAD       | American Male   | BAE        |  10 |  90.0 |       99.8 |  55.6 |        35.4 |   20.2 |  88.3 |        91.1 |
| fixed    | CLAD       | American Male   | BertAttack |  10 |  90.0 |       99.8 |  44.4 |        41.0 |    3.4 |  87.3 |        90.9 |
| fixed    | CLAD       | American Male   | PWWS       |  10 |  90.0 |       34.0 |  22.2 |       100.0 |  -77.8 |  91.4 |        98.8 |
| fixed    | CLAD       | American Male   | TextFooler |  10 |  90.0 |       99.8 |  55.6 |        50.1 |    5.5 |  87.7 |        85.2 |
| fixed    | CLAD       | British Female  | BAE        |  10 | 100.0 |       97.7 |  20.0 |        31.1 |  -11.1 |  86.6 |        91.1 |
| fixed    | CLAD       | British Female  | BertAttack |  10 | 100.0 |       97.7 |  10.0 |        40.8 |  -30.8 |  92.9 |        91.0 |
| fixed    | CLAD       | British Female  | PWWS       |  10 | 100.0 |       97.7 |  30.0 |        20.5 |    9.5 |  87.2 |        93.4 |
| fixed    | CLAD       | British Female  | TextFooler |  10 | 100.0 |       97.7 |  50.0 |        52.3 |   -2.3 |  81.1 |        86.0 |
| fixed    | CLAD       | British Male    | BAE        |  10 | 100.0 |       96.9 |  30.0 |        50.0 |  -20.0 |  89.7 |        92.2 |
| fixed    | CLAD       | British Male    | BertAttack |  10 | 100.0 |       96.9 |  30.0 |        59.5 |  -29.5 |  93.9 |        91.8 |
| fixed    | CLAD       | British Male    | PWWS       |  10 | 100.0 |       96.9 |  20.0 |        39.0 |  -19.0 |  94.6 |        93.6 |
| fixed    | CLAD       | British Male    | TextFooler |  10 | 100.0 |       96.9 |  30.0 |        70.2 |  -40.2 |  88.8 |        89.2 |
| fixed    | CLAD       | F5 Male         | BAE        |   5 | 100.0 |       93.2 |   0.0 |        89.5 |  -89.5 | nan   |        94.5 |
| fixed    | CLAD       | F5 Male         | BertAttack |   5 | 100.0 |       93.2 |   0.0 |        96.9 |  -96.9 | nan   |        95.4 |
| fixed    | CLAD       | F5 Male         | PWWS       |   5 | 100.0 |       93.2 |   0.0 |        82.2 |  -82.2 | nan   |        94.5 |
| fixed    | CLAD       | F5 Male         | TextFooler |   5 | 100.0 |       93.2 |  20.0 |        97.7 |  -77.7 |  82.2 |        93.9 |
| fixed    | RAWNET2    | American Female | BAE        |  10 | 100.0 |       83.2 |  10.0 |        73.7 |  -63.7 |  84.1 |        93.9 |
| fixed    | RAWNET2    | American Female | BertAttack |  10 | 100.0 |       83.2 |   0.0 |        80.6 |  -80.6 | nan   |        94.1 |
| fixed    | RAWNET2    | American Female | PWWS       |  10 | 100.0 |       83.2 |  10.0 |        56.7 |  -46.7 |  91.7 |        94.4 |
| fixed    | RAWNET2    | American Female | TextFooler |  10 | 100.0 |       83.2 |  10.0 |        91.6 |  -81.6 |  79.1 |        90.7 |
| fixed    | RAWNET2    | American Male   | BAE        |  10 | 100.0 |      100.0 |   0.0 |         0.0 |    0.0 | nan   |        88.6 |
| fixed    | RAWNET2    | American Male   | BertAttack |  10 | 100.0 |      100.0 |   0.0 |         0.0 |    0.0 | nan   |        90.6 |
| fixed    | RAWNET2    | American Male   | PWWS       |  10 | 100.0 |      100.0 |   0.0 |         0.0 |    0.0 | nan   |        92.9 |
| fixed    | RAWNET2    | American Male   | TextFooler |  10 | 100.0 |      100.0 |   0.0 |         0.0 |    0.0 | nan   |        83.5 |
| fixed    | RAWNET2    | British Female  | BAE        |  10 | 100.0 |       92.4 |   0.0 |        32.7 |  -32.7 | nan   |        91.8 |
| fixed    | RAWNET2    | British Female  | BertAttack |  10 | 100.0 |       92.4 |   0.0 |        50.9 |  -50.9 | nan   |        91.0 |
| fixed    | RAWNET2    | British Female  | PWWS       |  10 | 100.0 |       92.4 |   0.0 |        18.7 |  -18.7 | nan   |        93.2 |
| fixed    | RAWNET2    | British Female  | TextFooler |  10 | 100.0 |       92.4 |  10.0 |        51.2 |  -41.2 |  86.4 |        85.7 |
| fixed    | RAWNET2    | British Male    | BAE        |  10 | 100.0 |      100.0 |   0.0 |         0.6 |   -0.6 | nan   |        90.6 |
| fixed    | RAWNET2    | British Male    | BertAttack |  10 | 100.0 |      100.0 |   0.0 |         3.2 |   -3.2 | nan   |        90.1 |
| fixed    | RAWNET2    | British Male    | PWWS       |  10 | 100.0 |      100.0 |   0.0 |         0.1 |   -0.1 | nan   |        92.9 |
| fixed    | RAWNET2    | British Male    | TextFooler |  10 | 100.0 |      100.0 |   0.0 |         0.4 |   -0.4 | nan   |        84.5 |
| fixed    | RAWNET2    | F5 Male         | BAE        |   5 | 100.0 |       99.4 |   0.0 |        20.5 |  -20.5 | nan   |        91.3 |
| fixed    | RAWNET2    | F5 Male         | BertAttack |   5 | 100.0 |       99.4 |   0.0 |        30.3 |  -30.3 | nan   |        91.3 |
| fixed    | RAWNET2    | F5 Male         | PWWS       |   5 | 100.0 |       99.4 |   0.0 |        13.6 |  -13.6 | nan   |        93.6 |
| fixed    | RAWNET2    | F5 Male         | TextFooler |   5 | 100.0 |       99.4 |  20.0 |        21.9 |   -1.9 |  75.1 |        86.3 |
| paper    | AASIST2    | American Female | BAE        |  10 | 100.0 |       92.2 |  70.0 |        59.5 |   10.5 |  92.7 |        91.7 |
| paper    | AASIST2    | American Female | BertAttack |  10 | 100.0 |       92.2 |  70.0 |        70.8 |   -0.8 |  87.8 |        92.3 |
| paper    | AASIST2    | American Female | PWWS       |  10 | 100.0 |       92.2 |  80.0 |        43.1 |   36.9 |  90.1 |        92.6 |
| paper    | AASIST2    | American Female | TextFooler |  10 | 100.0 |       92.2 | 100.0 |        84.9 |   15.1 |  86.2 |        87.4 |
| paper    | AASIST2    | American Male   | BAE        |  10 |  80.0 |       90.4 |  50.0 |        55.4 |   -5.4 |  85.5 |        92.3 |
| paper    | AASIST2    | American Male   | BertAttack |  10 |  80.0 |       90.4 |  75.0 |        60.5 |   14.5 |  85.3 |        92.0 |
| paper    | AASIST2    | American Male   | PWWS       |  10 |  80.0 |       90.4 |  62.5 |        35.2 |   27.3 |  89.9 |        93.1 |
| paper    | AASIST2    | American Male   | TextFooler |  10 |  80.0 |       90.4 |  75.0 |        81.0 |   -6.0 |  83.8 |        87.0 |
| paper    | AASIST2    | British Female  | BAE        |  10 |  70.0 |       92.4 |  85.7 |        57.6 |   28.1 |  87.8 |        92.2 |
| paper    | AASIST2    | British Female  | BertAttack |  10 |  70.0 |       92.4 |  85.7 |        75.7 |   10.0 |  87.2 |        92.1 |
| paper    | AASIST2    | British Female  | PWWS       |  10 |  70.0 |       92.4 |  71.4 |        48.5 |   22.9 |  93.5 |        93.2 |
| paper    | AASIST2    | British Female  | TextFooler |  10 |  70.0 |       92.4 |  85.7 |        86.5 |   -0.8 |  87.0 |        87.8 |
| paper    | AASIST2    | British Male    | BAE        |  10 |  90.0 |       95.1 |  44.4 |        56.0 |  -11.6 |  89.0 |        91.5 |
| paper    | AASIST2    | British Male    | BertAttack |  10 |  90.0 |       95.1 |  44.4 |        64.4 |  -20.0 |  90.4 |        91.4 |
| paper    | AASIST2    | British Male    | PWWS       |  10 |  90.0 |       95.1 |  33.3 |        34.8 |   -1.5 |  88.5 |        92.3 |
| paper    | AASIST2    | British Male    | TextFooler |  10 |  90.0 |       95.1 |  55.6 |        77.0 |  -21.4 |  89.5 |        86.9 |
| paper    | AASIST2    | F5 Male         | BAE        |   5 |  80.0 |       88.5 | 100.0 |        62.8 |   37.2 |  92.2 |        92.8 |
| paper    | AASIST2    | F5 Male         | BertAttack |   5 |  80.0 |       88.5 | 100.0 |        69.0 |   31.0 |  93.0 |        93.6 |
| paper    | AASIST2    | F5 Male         | PWWS       |   5 |  80.0 |       88.5 |  75.0 |        53.1 |   21.9 |  91.4 |        94.4 |
| paper    | AASIST2    | F5 Male         | TextFooler |   5 |  80.0 |       88.5 | 100.0 |        64.0 |   36.0 |  89.9 |        90.3 |
| paper    | CLAD       | American Female | BAE        |  10 | 100.0 |       98.3 |  10.0 |        61.4 |  -51.4 |  87.4 |        92.3 |
| paper    | CLAD       | American Female | BertAttack |  10 | 100.0 |       98.3 |   0.0 |        72.2 |  -72.2 | nan   |        92.8 |
| paper    | CLAD       | American Female | PWWS       |  10 | 100.0 |       98.3 |  20.0 |        51.2 |  -31.2 |  95.2 |        93.8 |
| paper    | CLAD       | American Female | TextFooler |  10 | 100.0 |       98.3 |  20.0 |        82.6 |  -62.6 |  61.4 |        89.7 |
| paper    | CLAD       | American Male   | BAE        |  10 | 100.0 |       99.8 |   0.0 |        35.4 |  -35.4 | nan   |        91.1 |
| paper    | CLAD       | American Male   | BertAttack |  10 | 100.0 |       99.8 |   0.0 |        41.0 |  -41.0 | nan   |        90.9 |
| paper    | CLAD       | American Male   | PWWS       |  10 | 100.0 |       34.0 |   0.0 |       100.0 | -100.0 | nan   |        98.8 |
| paper    | CLAD       | American Male   | TextFooler |  10 | 100.0 |       99.8 |   0.0 |        50.1 |  -50.1 | nan   |        85.2 |
| paper    | CLAD       | British Female  | BAE        |  10 | 100.0 |       97.7 |   0.0 |        31.1 |  -31.1 | nan   |        91.1 |
| paper    | CLAD       | British Female  | BertAttack |  10 | 100.0 |       97.7 |   0.0 |        40.8 |  -40.8 | nan   |        91.0 |
| paper    | CLAD       | British Female  | PWWS       |  10 | 100.0 |       97.7 |   0.0 |        20.5 |  -20.5 | nan   |        93.4 |
| paper    | CLAD       | British Female  | TextFooler |  10 | 100.0 |       97.7 |   0.0 |        52.3 |  -52.3 | nan   |        86.0 |
| paper    | CLAD       | British Male    | BAE        |  10 | 100.0 |       96.9 |   0.0 |        50.0 |  -50.0 | nan   |        92.2 |
| paper    | CLAD       | British Male    | BertAttack |  10 | 100.0 |       96.9 |   0.0 |        59.5 |  -59.5 | nan   |        91.8 |
| paper    | CLAD       | British Male    | PWWS       |  10 | 100.0 |       96.9 |   0.0 |        39.0 |  -39.0 | nan   |        93.6 |
| paper    | CLAD       | British Male    | TextFooler |  10 | 100.0 |       96.9 |   0.0 |        70.2 |  -70.2 | nan   |        89.2 |
| paper    | CLAD       | F5 Male         | BAE        |   5 | 100.0 |       93.2 |  80.0 |        89.5 |   -9.5 |  90.2 |        94.5 |
| paper    | CLAD       | F5 Male         | BertAttack |   5 | 100.0 |       93.2 |  80.0 |        96.9 |  -16.9 |  87.6 |        95.4 |
| paper    | CLAD       | F5 Male         | PWWS       |   5 | 100.0 |       93.2 | 100.0 |        82.2 |   17.8 |  94.5 |        94.5 |
| paper    | CLAD       | F5 Male         | TextFooler |   5 | 100.0 |       93.2 | 100.0 |        97.7 |    2.3 |  94.9 |        93.9 |
| paper    | RAWNET2    | American Female | BAE        |  10 |  90.0 |       83.2 |  77.8 |        73.7 |    4.1 |  90.4 |        93.9 |
| paper    | RAWNET2    | American Female | BertAttack |  10 |  90.0 |       83.2 |  66.7 |        80.6 |  -13.9 |  85.8 |        94.1 |
| paper    | RAWNET2    | American Female | PWWS       |  10 |  90.0 |       83.2 |  77.8 |        56.7 |   21.1 |  90.1 |        94.4 |
| paper    | RAWNET2    | American Female | TextFooler |  10 |  90.0 |       83.2 |  88.9 |        91.6 |   -2.7 |  82.7 |        90.7 |
| paper    | RAWNET2    | American Male   | BAE        |  10 | 100.0 |      100.0 |   0.0 |         0.0 |    0.0 | nan   |        88.6 |
| paper    | RAWNET2    | American Male   | BertAttack |  10 | 100.0 |      100.0 |   0.0 |         0.0 |    0.0 | nan   |        90.6 |
| paper    | RAWNET2    | American Male   | PWWS       |  10 | 100.0 |      100.0 |   0.0 |         0.0 |    0.0 | nan   |        92.9 |
| paper    | RAWNET2    | American Male   | TextFooler |  10 | 100.0 |      100.0 |   0.0 |         0.0 |    0.0 | nan   |        83.5 |
| paper    | RAWNET2    | British Female  | BAE        |  10 | 100.0 |       92.4 |  30.0 |        32.7 |   -2.7 |  89.5 |        91.8 |
| paper    | RAWNET2    | British Female  | BertAttack |  10 | 100.0 |       92.4 |  40.0 |        50.9 |  -10.9 |  85.4 |        91.0 |
| paper    | RAWNET2    | British Female  | PWWS       |  10 | 100.0 |       92.4 |  40.0 |        18.7 |   21.3 |  91.2 |        93.2 |
| paper    | RAWNET2    | British Female  | TextFooler |  10 | 100.0 |       92.4 |  90.0 |        51.2 |   38.8 |  72.5 |        85.7 |
| paper    | RAWNET2    | British Male    | BAE        |  10 | 100.0 |      100.0 |  40.0 |         0.6 |   39.4 |  84.5 |        90.6 |
| paper    | RAWNET2    | British Male    | BertAttack |  10 | 100.0 |      100.0 |  30.0 |         3.2 |   26.8 |  85.1 |        90.1 |
| paper    | RAWNET2    | British Male    | PWWS       |  10 | 100.0 |      100.0 |   0.0 |         0.1 |   -0.1 | nan   |        92.9 |
| paper    | RAWNET2    | British Male    | TextFooler |  10 | 100.0 |      100.0 |  40.0 |         0.4 |   39.6 |  79.0 |        84.5 |
| paper    | RAWNET2    | F5 Male         | BAE        |   5 |  40.0 |       99.4 | 100.0 |        20.5 |   79.5 |  90.8 |        91.3 |
| paper    | RAWNET2    | F5 Male         | BertAttack |   5 |  40.0 |       99.4 | 100.0 |        30.3 |   69.7 |  95.1 |        91.3 |
| paper    | RAWNET2    | F5 Male         | PWWS       |   5 |  40.0 |       99.4 | 100.0 |        13.6 |   86.4 |  94.8 |        93.6 |
| paper    | RAWNET2    | F5 Male         | TextFooler |   5 |  40.0 |       99.4 | 100.0 |        21.9 |   78.1 |  97.6 |        86.3 |
