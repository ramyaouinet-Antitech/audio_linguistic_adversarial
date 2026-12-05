# Clean detector evaluation (KokoroTTS, fixed audio pipeline)

Synthetic: 100 held-out TTS clips. Real: vctk (200 clips), librispeech (200 clips). Accepted / caught at P(real) > 0.5; AUC and EER are threshold-free.

| detector   | voice    | real_set    |   calibration_sentences |   tts_caught |   real_accepted |   spoof_f1 |   bonafide_f1 |   auc |   eer |   mean_p_real_tts |   mean_p_real_real |
|:-----------|:---------|:------------|------------------------:|-------------:|----------------:|-----------:|--------------:|------:|------:|------------------:|-------------------:|
| RAWNET2    | af_heart | vctk        |                       0 |        0.960 |           0.775 |      0.797 |         0.864 | 0.978 | 0.050 |             0.051 |              0.793 |
| RAWNET2    | af_heart | librispeech |                       0 |        0.960 |           0.230 |      0.549 |         0.368 | 0.636 | 0.390 |             0.051 |              0.304 |
| CLAD       | af_heart | vctk        |                      40 |        0.940 |           0.705 |      0.743 |         0.813 | 0.951 | 0.100 |             0.090 |              0.684 |
| CLAD       | af_heart | librispeech |                      40 |        0.940 |           0.090 |      0.500 |         0.161 | 0.344 | 0.618 |             0.090 |              0.138 |
| AASIST2    | af_heart | vctk        |                     400 |        0.770 |           0.805 |      0.713 |         0.839 | 0.926 | 0.230 |             0.226 |              0.843 |
| AASIST2    | af_heart | librispeech |                     400 |        0.770 |           0.220 |      0.463 |         0.330 | 0.514 | 0.410 |             0.226 |              0.316 |
