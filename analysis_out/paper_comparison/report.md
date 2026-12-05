# Replication vs paper (Tables A4-A6)

- Cells run: 5 (per configuration: paper 5); transcripts per cell: [10] (paper: up to 1,439)
- COS: encoder used during the attack (SBERT unless --similarity use)
- Paper means below are over the same detector/voice/attack cells that were run.
- With ~10 transcripts per cell a single cell's ASR is very noisy (95% CI about ±30 points); the per-detector and per-attack means pool 16-20 cells.

## By detector

| config   | detector   |   cells |    OC |   paper_OC |   ASR |   paper_ASR |   pooled_ASR |   COS |   paper_COS |
|:---------|:-----------|--------:|------:|-----------:|------:|------------:|-------------:|------:|------------:|
| paper    | RAWNET2    |       5 | 100.0 |       98.5 |  30.0 |         4.6 |         30.0 |  92.6 |        90.3 |

## By attack

| config   | attack     |   cells |    OC |   paper_OC |   ASR |   paper_ASR |   pooled_ASR |   COS |   paper_COS |
|:---------|:-----------|--------:|------:|-----------:|------:|------------:|-------------:|------:|------------:|
| paper    | BAE        |       1 | 100.0 |      100.0 |  40.0 |         0.6 |         40.0 |  93.9 |        90.6 |
| paper    | BertAttack |       1 | 100.0 |      100.0 |  30.0 |         3.2 |         30.0 |  91.5 |        90.1 |
| paper    | PWWS       |       2 | 100.0 |       96.2 |  20.0 |         9.4 |         20.0 |  95.2 |        93.1 |
| paper    | TextFooler |       1 | 100.0 |      100.0 |  40.0 |         0.4 |         40.0 |  89.7 |        84.5 |

## By voice

| config   | voice          |   cells |    OC |   paper_OC |   ASR |   paper_ASR |   pooled_ASR |   COS |   paper_COS |
|:---------|:---------------|--------:|------:|-----------:|------:|------------:|-------------:|------:|------------:|
| paper    | British Female |       1 | 100.0 |       92.4 |  40.0 |        18.7 |         40.0 |  95.2 |        93.2 |
| paper    | British Male   |       4 | 100.0 |      100.0 |  27.5 |         1.1 |         27.5 |  91.7 |        89.5 |

## Agreement with the paper's cell ranking

- paper: 5 cells, Spearman ρ(ASR, paper ASR) = 0.45, mean |ASR − paper| = 25.4 points, mean ASR − paper = +25.4 points

## All cells

| config   | detector   | voice          | attack     |   n |    OC |   paper_OC |   ASR |   paper_ASR |   dASR |   COS |   paper_COS |
|:---------|:-----------|:---------------|:-----------|----:|------:|-----------:|------:|------------:|-------:|------:|------------:|
| paper    | RAWNET2    | British Female | PWWS       |  10 | 100.0 |       92.4 |  40.0 |        18.7 |   21.3 |  95.2 |        93.2 |
| paper    | RAWNET2    | British Male   | BAE        |  10 | 100.0 |      100.0 |  40.0 |         0.6 |   39.4 |  93.9 |        90.6 |
| paper    | RAWNET2    | British Male   | BertAttack |  10 | 100.0 |      100.0 |  30.0 |         3.2 |   26.8 |  91.5 |        90.1 |
| paper    | RAWNET2    | British Male   | PWWS       |  10 | 100.0 |      100.0 |   0.0 |         0.1 |   -0.1 | nan   |        92.9 |
| paper    | RAWNET2    | British Male   | TextFooler |  10 | 100.0 |      100.0 |  40.0 |         0.4 |   39.6 |  89.7 |        84.5 |
