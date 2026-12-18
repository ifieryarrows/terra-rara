# CopperMind 5D Tahmin Hattında Chronos-3, Covariate Yapısı ve Karar-Faydası Denetim Raporu (18 Aralık 2026)

## 1. Yönetici Özeti ve Bağlayıcı Karar (`NO-GO`)

Bu çalışma, Aralık 2026'da yayımlanan **Amazon Chronos-3** (`chronos-forecasting==3.0.0`: `small 156M`, `base 473M`, `large 1.5B`) mimarisini, dışsal/fiziksel **covariate** beslemelerini, `aggregation` (`sum`/`max`/`min`) katmanını ve `103` kuantil çıktısını; CopperMind'ın mevcut **`TFT-ASRO` + `amazon/chronos-2` (zero-shot, tek değişkenli `HG=F`) + `EWMA-0.94 / HAR-YZ-Rough` + İki Sütunlu `Tactical 5D v7` + `Asymmetric Split CQR`** hattı içinde **sıfır sızıntı**, **8-fold / 5-hafta-günü-offset karar-faydası**, **DSR / CSCV PBO**, **`90% MCS`** ve **HF Space / GitHub Actions CPU üretim kısıtları** altında test etmiştir.

**Nihai Karar: Üretim hattına zorlama geçiş YAPILMAYACAKTIR (`NO-GO`).** Mevcut `TFT-ASRO + amazon/chronos-2 (univariate) + EWMA-0.94/HAR-YZ-Rough + Tactical 5D v7 + Asymmetric Split CQR` üretim mimarisi korunmakta, `foundation_prior.py` içindeki `cross_learning=False` koruması muhafaza edilmektedir.

Üç temel araştırma sorusunun kanıtlı yanıtları:
1. **Covariate & Mimari Rolü:** Hem `Chronos-2` hem `Chronos-3` modellerine durağan makro/fiziksel değişkenler (`macro_fair_value_zscore`, `DX_Y_NYB_ret5`, `LME cash-3m`, `LME stock`, `COMEX-LME arb`, `COT`) verildiğinde `TFT-ASRO`'ya olan Spearman ortogonalliği aşınmaktadır (`c2_uni`: `-0.056` $\to$ `+0.058`; `c3b_uni_clean`: `+0.031` $\to$ `+0.175`; `c3l_uni_clean`: `+0.068` $\to$ `+0.210`). Birleşik portföyde `c2_cov_*` varyantlarının tamamı `5-offset Sharpe`'ı düşürmüş (`+0.3175` $\to$ `+0.0391..+0.2642`) ve 2010–2018 yarısında negatif IC vermiştir. `c3b_cov_phys_clean` (`+0.0956`) ve `c3b_cov_macro_phys_clean` (`+0.2932`) `TFT_ASRO_Only` (`+0.3371`) gerisinde kalmıştır. `Tactical 5D v7` içine herhangi bir foundation prior eklendiğinde koşulsuz `LogLoss` (`1.07772` $\to$ `1.07908..1.07997`) ve `Brier` (`0.65297` $\to$ `0.65392..0.65459`) bozulmuş, aktif kapsama `%31.80`'den `%23.50..%25.30`'a düşmüştür.
2. **Adil Model Boyutu, Konfigürasyon ve CPU Gerçekliği:** GPU gerektiren `chronos-3-large` (1.5B) `base` (473M) modelinden daha düşük performans vermiş, saf CPU tüketiminde (`7.82 GB VmHWM`, `3015.1 MB` disk) tamamen elenmiştir. `chronos-3-base` (473M) iki dönem arasında pozitif IC koruyan en güçlü aday olsa da (`c3b_uni_clean`: `H1=+0.0887`, `H2=+0.0585`), **98 deneme** genelinde `CSCV PBO (S=16) = 0.7448` (`blends = 0.7280`) ve maksimum `DSR = 0.1835` (`Blend_ProdGate_c3b_uni_def DSR = 0.0887`) ile aşırı-uyum/şans şüphesini geçememiştir. Varsayılan `context_upsampling=True + symmetric_averaging=True` ayarları `c3b` üzerinde saf CPU `150`-bar doğrulama süresini `0.45 dk`'dan `17.6 dk`'ya (4 thread) çıkarmakta ve tekil CQR sonrasında Bayer-Dimitriadis `ESRp` testini (`0.0430 < 0.05`) ihlal etmektedir. HF Space (2 vCPU) ve GHA (4 vCPU) ortamında `chronos-3-base` (`946.8 MB` blob, **`3.63 GB` saf CPU `VmHWM`**, `5.37 s` soğuk yükleme, `1.59 s` varsayılan tekil çıkarım, `17.6 dk` haftalık val), `chronos-2` (`477.9 MB`, `1.33 GB VmHWM`, `153.5 ms`, `0.13 dk`) karşısında riske değen istatistiksel üstünlük sunamamıştır.
3. **`aggregation` (`max`/`min`/`sum`) ve `103` Kuantil:** Causal günlük log-getirilerde `aggregation="sum"` 2010–2018 yarısında başarısız olmuş (`c3b H1_IC = -0.0194`, `ESRp = 0.0000`) ve blend katkısı sıfır kalmıştır (`+0.3369` vs `TFT +0.3371`). `aggregation="max"/"min"` (`Tactical 5D v7 RidgeCV` `MFE R²=-0.0199 / Sp=+0.1351`, `MAE R²=+0.0236 / Sp=+0.1689`) karşısında sıfır-atışta büyük pozitif/negatif sapma üretmiş (`MFE R²=-0.2049..-0.2772`, `MAE R²=-0.0307..-0.1959`), fold-içi Ridge kalibrasyonunda sıralama korelasyonunu (`Sp +0.036..+0.058`) düşürmüş, 50/50 karışımda yalnızca ortalama büzüşmesiyle `MFE R²=+0.0118` gösterirken her iki hedefte Spearman korelasyonunu azaltmış ve bariyer `Active Sharpe` (`+0.6291`) değerini hiç iyileştirmemiştir. `103` kuantil çıktısı (`0.001..0.999`) Chronos-2'nin ham `9q` eksik-kuyruk sorununu düzelten faydalı bir çözünürlük sağlasa da, Chronos-3'te ekstrem uçlar aşırı genişlediği için `FRTB 3.0–5.6` / `Z2 = +2.57..+6.58` / `ESRp = 0.0000` ile katı ES testinden reddedilmiş; mevcut `Asymmetric Split CQR` ise `TFT_ASRO_Only` (`W80=0.12507, FRTB=8.2, ESRp=0.5046`) ve `Blend_ProdGate_c2_uni` (`W80=0.12534, FRTB=7.8, ESRp=0.4270`) ile `90% MCS` içinde kalarak aynı risk konisi kalitesini sağlamıştır.

---

## 2. Deney Düzeneği, Veri Kapsamı ve Sıfır-Sızıntı Doğrulaması (`CHECK 0`)

- **Veri Seti (17.5 Yıl, `master_df_17y.parquet`):** 18 sembol genelinde `76,953` fiyat barı; `HG=F` için hafta sonu hayalet barlarından arındırılmış `4,402` işlem günü (`2009-06-01` – `2026-11-27`). Özellik üretimi sonrası `4,342 × 407` matris (`2009-08-25` – `2026-11-27`; geçerli 5D gözlem `4,337`). Westmetall 2008–2025 ve CFTC COT fiziksel veri önbelleği dahil edildi.
- **Doğrulama Mimarisi:**
  - İki dönem testi için pre-OOS `2010-01-04` – `2018-12-10` arası çakışmasız `450` başlangıç (`pre_oos_noov`) + OOS `2018-12-11` – `2026-11-19` arası `8 × 250 = 2,000` gün genişleyen pencere (fold başına `n_val = 156` gün, toplam `1,248` doğrulama başlangıcı; birleşim kümesi `2,575` başlangıç noktası).
  - Colab **Tesla T4** GPU (`15.64 GB` VRAM, `torch 2.14.1+cu130`, `chronos-forecasting==3.0.0`) üzerinde `41` (`29` yönsel + `12` `max`/`min`) model varyantı üretildi ve `98` strateji/karışım değerlendirildi.
- **Chronos-3 API & Kritik Sızıntı Bulguları (`step2_api_and_leakage.json`):**
  - `Chronos3Pipeline.quantiles`: **103 seviye** (`[0.001, 0.005, 0.01, ..., 0.99, 0.995, 0.999]`); `Chronos2Pipeline.quantiles`: **21 seviye** (`[0.01, 0.05, ..., 0.99]`).
  - `Chronos3Pipeline.predict` varsayılan parametreleri: `batch_size=128`, `cross_learning=True`, `symmetric_averaging=True`, `context_upsampling=True`, `trend_differencing=False`, `clip_nonnegative=True`. `aggregation` (`"sum"|"max"|"min"`) verildiğinde pipeline kaynak kodu otomatik olarak `symmetric_averaging=False`, `trend_differencing=False`, `context_upsampling=False` uygular.
  - **`cross_learning=True` Sızıntı Tuzağı:** Varsayılan ayarlarla kayar pencere batch'i verildiğinde `batch_size=1` ile `batch_size=N` tahminleri arasında **`max_diff = 1.3754`**, **`mean_diff = 0.2143`** düzeyinde şiddetli batch-içi gelecek sızıntısı gözlenmiştir.
  - **`cross_learning=False` ve Mutant Gelecek-Bozma Testi (`cutoff = 2025-04-03`):**

| Doğrulama Testi | Tekil vs Batch (`batch_size=1` vs `N`) | Mutant Gelecek-Bozma (`cutoff=2025-04-03`) |
| --- | --- | --- |
| `chronos-3` (`fp32`, tek değişkenli, `cross_learning=False`) | `1.43e-06` | — |
| `chronos-3` (`fp32`, covariate'li, `cross_learning=False`) | `9.54e-07` | `0.00e+00` (`0.0`) |
| `chronos-3` (`fp32`, `aggregation=max/min/sum`, `cross_learning=False`) | `4.77e-07 .. 1.91e-06` | `0.00e+00` (`0.0`) |
| `chronos-2` (`fp32`, tek değişkenli / covariate'li, `cross_learning=False`) | `2.38e-07` / `4.77e-07` | `0.00e+00` (`0.0`) |
| `feature_store` / `HAR-GJR` / `Tactical 5D v7` | — | `0.00e+00` (`0.0`) |
| `chronos-3` karma duyarlılık (`bf16` vs `fp16` batch sapması) | `1.10e-02` (`bf16`), `1.86e-03` (`fp16`) | Reprodüksiyon için `fp32` zorunlu |

---

## 3. Soru 1 Bulguları: Covariate Yapısı, Ortogonallik ve Birleşik Performans

### 3.1. `TFT-ASRO` ile Ortogonallik Korelasyonu (OOS `2,000` Gün)

Tek değişkenli modeller (`c2_uni`, `c3b_uni_clean`, `c3s_uni_clean`) yalnızca `HG=F` fiyat dinamiğine baktığından `TFT-ASRO` (`tft_pure`, `tft_hb`) ve `Tactical 5D` (`tac_z_dir`) ile neredeyse sıfır veya hafif negatif korelasyona sahiptir. Aynı durağan makro/fiziksel özellikleri foundation modele vermek ise tahmini `TFT-ASRO`'ya yaklaştırıp ensemble çeşitliliğini zayıflatmaktadır:

| Model Varyantı | Spearman vs `tft_pure` | Spearman vs `tft_hb` | Spearman vs `tac_z_dir` | Spearman vs `c2_uni` |
| --- | --- | --- | --- | --- |
| `c2_uni` (Mevcut Üretim) | `-0.056` | `-0.100` | `-0.068` | `+1.000` |
| `c2_cov_macro_phys` | `+0.058` | `+0.042` | `+0.034` | `+0.500` |
| `c3s_uni_clean` | `+0.102` | `-0.063` | `-0.125` | `+0.457` |
| `c3s_cov_macro_phys_clean` | `+0.180` | `+0.045` | `+0.026` | `+0.538` |
| `c3b_uni_clean` | `+0.031` | `-0.099` | `-0.133` | `+0.479` |
| `c3b_uni_def` | `+0.056` | `-0.118` | `-0.146` | `+0.555` |
| `c3b_cov_macro_phys_clean` | `+0.175` | `+0.084` | `+0.040` | `+0.426` |
| `c3l_uni_clean` | `+0.068` | `-0.145` | `-0.176` | `+0.511` |
| `c3l_cov_macro_phys_clean` | `+0.210` | `+0.036` | `+0.025` | `+0.497` |

### 3.2. İki Dönem Tutarlılığı (`2010–2018` vs `2018–2026`) ve Birleşik `5-Offset` Karar Faydası

Ham fiyat covariate'leri (`raw4`: `DX-Y.NYB, CL=F, COPX, ALI=F`), durağan makro (`macro`), fiziksel (`phys`: LME/COT/arb) ve birleşik (`macro_phys`) setleri hem üretim doğrulama kapısı (`ProdGate`, `w=0.25 orthogonal_additive`) hem `Convex65` altında test edilmiştir:

| Aday / Karışım | `H1_IC` (`10–18`) | `H2_IC` (`18–26`) | 2-Yarı İşaret | `DA2k` | `5-Off Sh4` `[min, max]` | `5-Off Sh8` | `PF` | `MDD` | `DSR` | `W80` | `FRTB` / `ESRp` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `TFT_ASRO_Only` (Taban) | — | `+0.0765` | — | `0.5210` | `+0.3371` `[-0.13,+0.61]` | `+0.2681` | `1.1419` | `-39.85%` | `0.0571` | `0.12507` | `8.2` / `0.5046` |
| `Blend_ProdGate_c2_uni` (Aktif) | `-0.0905` | `+0.0485` | `False` | `0.5225` | `+0.3175` `[-0.00,+0.62]` | `+0.2460` | `1.1322` | `-39.07%` | `0.0511` | `0.12534` | `7.8` / `0.4270` |
| `Blend_ProdGate_c2_cov_raw4` | `-0.0795` | `+0.0695` | `False` | `0.5190` | `+0.2642` `[-0.21,+0.64]` | `+0.1902` | `1.1128` | `-40.34%` | `0.0371` | `0.12509` | `7.8` / `0.5183` |
| `Blend_ProdGate_c2_cov_macro` | `-0.0351` | `+0.0393` | `False` | `0.5065` | `+0.0809` `[-0.31,+0.51]` | `+0.0138` | `1.0384` | `-39.91%` | `0.0108` | `0.12597` | `8.4` / `0.4901` |
| `Blend_ProdGate_c2_cov_phys` | `-0.0860` | `+0.0702` | `False` | `0.5145` | `+0.0391` `[-0.23,+0.21]` | `-0.0268` | `1.0171` | `-46.67%` | `0.0079` | `0.12535` | `8.4` / `0.5260` |
| `Blend_ProdGate_c2_cov_macro_phys` | `-0.0507` | `+0.0350` | `False` | `0.5200` | `+0.1230` `[-0.26,+0.42]` | `+0.0580` | `1.0514` | `-41.53%` | `0.0148` | `0.12595` | `8.4` / `0.4750` |
| `Blend_ProdGate_c3s_cov_macro_clean` | `-0.0217` | `+0.0548` | `False` | `0.5265` | `+0.5059` `[+0.18,+0.69]` | `+0.4346` | `1.2155` | `-26.05%` | `0.1321` | `0.12554` | `8.2` / `0.3114` |
| `Blend_ProdGate_c3s_cov_macro_phys_clean` | `+0.0339` | `+0.0632` | `True` | `0.5275` | `+0.4010` `[+0.06,+0.50]` | `+0.3336` | `1.1674` | `-38.37%` | `0.0808` | `0.12531` | `8.4` / `0.4177` |
| `Blend_ProdGate_c3b_cov_raw4_clean` | `+0.0572` | `+0.1176` | `True` | `0.5305` | `+0.4465` `[-0.09,+0.75]` | `+0.3800` | `1.1923` | `-33.14%` | `0.1004` | `0.12490` | `8.8` / `0.4297` |
| `Blend_ProdGate_c3b_cov_macro_clean` | `-0.0546` | `+0.0351` | `False` | `0.5215` | `+0.4406` `[+0.20,+0.67]` | `+0.3686` | `1.1856` | `-29.19%` | `0.0976` | `0.12583` | `8.6` / `0.2671` |
| `Blend_ProdGate_c3b_cov_phys_clean` | `+0.0423` | `+0.0428` | `True` *(noov `-0.0222`)* | `0.5165` | `+0.0956` `[-0.12,+0.27]` | `+0.0300` | `1.0380` | `-43.57%` | `0.0121` | `0.12594` | `8.4` / `0.3071` |
| `Blend_ProdGate_c3b_cov_macro_phys_clean` | `+0.0016` | `+0.0853` | `True` | `0.5240` | `+0.2932` `[+0.01,+0.59]` | `+0.2261` | `1.1209` | `-37.52%` | `0.0443` | `0.12563` | `8.6` / `0.3173` |
| `Blend_ProdGate_c3l_cov_macro_phys_clean` | `+0.0138` | `+0.0267` | `True` *(noov `-0.0283`)* | `0.5165` | `+0.2371` `[-0.09,+0.64]` | `+0.1689` | `1.0986` | `-43.21%` | `0.0315` | `0.12568` | `8.4` / `0.3419` |

- **`Tactical 5D v7` Başlık 1B Entegrasyon Testi:** Fold-içi nedensel standardize edilmiş foundation `q50` sinyalinin Head 1B'ye `0.25` ağırlıkla enjeksiyonu her modelde **olasılık kalibrasyonunu (`LogLoss` ve `Brier`) bozmuştur**:

| `Tactical 5D v7` Varyantı | `LogLoss` (`Clim=1.09025`) | `Brier` (`Clim=0.66143`) | `Active Cov` (`min_fold`) | `Active DA` | `RealHit40` | `TinyFalseHit` | `Target Hit` / `Inval Hit` | `5-Off ActSh4` (`PF`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Tactical_5D_v7_Baseline` | **`1.07772`** | **`0.65297`** | **`0.3180`** (`0.1720`) | `0.5770` | `0.5831` | **`0.0132`** | `0.3525` / `0.3453` | `+0.6291` (`1.5446`) |
| `plus_c2_uni` | `1.07908` | `0.65394` | `0.2350` (`0.1000`) | `0.5851` | `0.5884` | `0.0164` | `0.3700` / `0.3426` | `+0.6954` (`1.7980`) |
| `plus_c2_cov_macro_phys` | `1.07975` | `0.65438` | `0.2430` (`0.1120`) | `0.5844` | `0.6000` | `0.0161` | `0.3687` / `0.3455` | `+0.7564` (`1.8777`) |
| `plus_c3b_uni_clean` | `1.07946` | `0.65421` | `0.2520` (`0.1120`) | `0.5774` | `0.5845` | `0.0155` | `0.3623` / `0.3516` | `+0.6397` (`1.6570`) |
| `plus_c3b_cov_macro_phys_clean` | `1.07997` | `0.65459` | `0.2415` (`0.1080`) | `0.5880` | `0.5936` | `0.0156` | `0.3633` / `0.3434` | `+0.6979` (`1.7882`) |
| `plus_c3b_agg_sum_logret` | `1.07908` | `0.65392` | `0.2530` (`0.1120`) | `0.5771` | `0.5850` | `0.0155` | `0.3634` / `0.3499` | `+0.6456` (`1.6794`) |
| `plus_c3l_cov_macro_phys_clean` | `1.07953` | `0.65424` | `0.2480` (`0.1120`) | `0.5847` | `0.5931` | `0.0157` | `0.3637` / `0.3451` | `+0.6830` (`1.7485`) |

---

## 4. Soru 2 Bulguları: Model Boyutu, Çıkarım Bayrakları, `PBO/DSR/MCS` ve Üretim Gerçekliği

### 4.1. Boyut Ölçekleme (`small 156M` vs `base 473M` vs `large 1.5B`) ve `2×2` Bayrak Ablasyonu

`context_upsampling` (4× günlük bar tekrarı) ve `symmetric_averaging` bayraklarının kapatılması (`clean = False/False`) vs varsayılan (`def = True/True`) hem GPU hızında (~5–8× fark) hem istatistikte net ayrım göstermiştir:

| Varyant (`Asymmetric CQR` ile) | `DA2k` | `IC` | `5-Off Sh4` `[min, max]` | `PF` | `DSR` | `PI80` | `W80` | `FZ0` | `Z2` / `ESRp` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Solo_CQR_c2_uni` | `0.5270` | `+0.0485` | `+0.4028` `[+0.03,+0.79]` | `1.1713` | `0.0794` | `0.8015` | `0.12963` | `-3.8705` | `+0.26` / `0.5140` |
| `Solo_CQR_c3s_uni_clean` (`F/F`) | `0.5125` | `+0.0216` | `+0.0847` `[-0.20,+0.44]` | `1.0367` | `0.0111` | `0.8060` | `0.12917` | `-3.7074` | `+0.70` / `0.5029` |
| `Solo_CQR_c3s_uni_noups` (`F/T`) | `0.5210` | `+0.0250` | `+0.1484` `[-0.13,+0.33]` | `1.0600` | `0.0173` | `0.8115` | `0.12895` | `-3.7233` | `+0.68` / `0.0948` |
| `Solo_CQR_c3s_uni_nosym` (`T/F`) | `0.5075` | `+0.0293` | `+0.1149` `[-0.22,+0.46]` | `1.0481` | `0.0137` | `0.8235` | `0.12892` | `-3.5906` | `+1.44` / `0.2427` |
| `Solo_CQR_c3s_uni_def` (`T/T`) | `0.5315` | `+0.0425` | `+0.3771` `[+0.09,+0.67]` | `1.1584` | `0.0699` | `0.8220` | `0.12837` | `-3.6334` | `+1.07` / `0.1735` |
| `Blend_ProdGate_c3s_uni_clean` | `0.5090` | `+0.0685` | `+0.1983` `[-0.11,+0.49]` | `1.0817` | `0.0244` | `0.8075` | `0.12537` | `-3.8825` | `+0.46` / `0.5420` |
| `Blend_ProdGate_c3s_uni_def` | `0.5250` | `+0.0818` | `+0.4271` `[-0.08,+0.74]` | `1.1819` | `0.0917` | `0.8105` | `0.12512` | `-3.8705` | `+0.54` / `0.4630` |
| `Solo_CQR_c3b_uni_clean` | `0.5265` | `+0.0585` | `+0.2637` `[-0.08,+0.60]` | `1.1120` | `0.0363` | `0.8180` | `0.12830` | `-3.7656` | `+0.64` / `0.0775` |
| `Solo_CQR_c3b_uni_def` | `0.5450` | `+0.0587` | `+0.4870` `[+0.20,+0.91]` | `1.2088` | `0.1202` | `0.8175` | `0.12781` | `-3.7102` | `+0.73` / **`0.0430`** |
| `Blend_ProdGate_c3b_uni_clean` | `0.5245` | `+0.0882` | `+0.3739` `[+0.08,+0.80]` | `1.1579` | `0.0694` | `0.8110` | `0.12509` | `-3.8983` | `+0.49` / `0.4262` |
| `Blend_ProdGate_c3b_uni_clean_ctx512` | `0.5305` | `+0.0888` | `+0.4554` `[+0.07,+0.80]` | `1.1948` | `0.1054` | `0.8085` | `0.12515` | `-3.8939` | `+0.41` / `0.5186` |
| `Blend_ProdGate_c3b_uni_def` | `0.5260` | `+0.0945` | `+0.4206` `[+0.14,+0.70]` | `1.1782` | `0.0887` | `0.8120` | `0.12492` | `-3.8900` | `+0.51` / `0.5019` |
| `Blend_Cvx65_c3b_uni_def` | `0.5390` | `+0.0793` | `+0.5017` `[+0.12,+0.93]` | `1.2211` | `0.1288` | `0.8160` | `0.12609` | `-3.7790` | `+0.55` / `0.1899` |
| `Blend_ProdGate_c3l_uni_clean` | `0.5165` | `+0.0849` | `+0.2717` `[-0.17,+0.64]` | `1.1145` | `0.0389` | `0.8105` | `0.12513` | `-3.9060` | `+0.46` / `0.4869` |
| `Blend_ProdGate_c3l_uni_def` | `0.5280` | `+0.0948` | `+0.4210` `[+0.13,+0.78]` | `1.1791` | `0.0890` | `0.8120` | `0.12502` | `-3.8870` | `+0.53` / `0.5104` |
| `Blend_Cvx65_c3l_uni_def` | `0.5360` | `+0.0951` | `+0.4563` `[+0.02,+0.84]` | `1.1955` | `0.1045` | `0.8200` | `0.12655` | `-3.7216` | `+1.01` / `0.6947` |

- **Çoklu Deneme Cezası (`CSCV PBO` & `DSR`) ve Anti-`TinyBenchmaxxing`:**
  - `N = 98` deneme havuzunda **`CSCV PBO (S=16)` = `0.7448`** (yalnızca blend havuzunda **`0.7280`**) çıkmıştır (`> 0.50` aşırı-uyum bölgesi). En yüksek tekil Sharpe (`Solo_CQR_c3s_cov_macro_clean +0.5844`) bile **`DSR = 0.1835`** ile istatistiksel anlamlılıktan uzaktır; `Blend_ProdGate_c3b_uni_def` (`DSR = 0.0887`), `Blend_Cvx65_c3b_uni_def` (`DSR = 0.1288`, `CWp = 0.3345`).
  - Tüm `Chronos-2`/`Chronos-3` yönsel karışımları **`RealHit40 = 1.3% – 5.0%`** ve **`TinyFalseHit = 47.0% – 57.5%`** sergilemiştir (`Tactical 5D v7`: `RealHit40 = 58.31%, TinyFalseHit = 1.32%`).
- **`90% Model Confidence Set (MCS)` Kuyruk Testi (Çakışmasız `Winkler-80` ve `FZ0`):**
  - `TFT_ASRO_Only`: `W80_p = 0.8413`, `FZ0_p = 0.9688` (**her ikisinde %90 MCS içinde**).
  - `Blend_ProdGate_c2_uni`: `W80_p = 0.8413`, `FZ0_p = 0.8287` (**her ikisinde %90 MCS içinde**).
  - `Blend_ProdGate_c3b_uni_clean`: `W80_p = 1.0000`, `FZ0_p = 0.4775` (`W80` farkı yalnızca `0.12509` vs `0.12534`).
  - `Blend_Cvx65_c3b_uni_clean` & `Solo_CQR_c3b_uni_clean` & `Solo_CQR_c3l_uni_clean` & `Blend_Cvx65_c3l_uni_clean`: `FZ0` testinde **`p = 0.0000` ile %90 MCS dışına atılmıştır**.

### 4.2. Üretim Gerçekliği: Saf CPU Bellek (`CUDA_VISIBLE_DEVICES=""`), Disk ve Gecikme Kıyaslaması

| Model | `blobs/` Disk | Saf CPU `RSS (infer)` | Saf CPU `VmHWM` | Soğuk Yükleme (2t) | Canlı Tekil `clean` / `def` (2t) | Canlı `cov6` `clean` (2t) | 150-Bar Doğrulama (`clean` / `def`, 2t) | 150-Bar Doğrulama (`clean` / `def`, 4t GHA) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `amazon/chronos-2` (`120M`) | `477.9 MB` | `1.362 GB` | **`1.33 GB`** | `0.55 s` | `153.5 ms` / `153.5 ms` | `346.7 ms` | `0.12 dk` / `0.12 dk` | `0.13 dk` / `0.13 dk` |
| `amazon/chronos-3-small` (`156M`) | `311.3 MB` | `1.512 GB` | **`1.77 GB`** | `0.95 s` | `156.9 ms` / `444.6 ms` | `444.5 ms` | `0.14 dk` / `0.92 dk` | `0.13 dk` / `6.13 dk` |
| `amazon/chronos-3-base` (`473M`) | `946.8 MB` | `2.788 GB` | **`3.63 GB`** | `5.37 s` | `490.8 ms` / `1589.4 ms` | `1537.1 ms` | `0.59 dk` / `2.64 dk` | `0.45 dk` / **`17.60 dk`** |
| `amazon/chronos-3-large` (`1.5B`) | `3015.1 MB` | `6.928 GB` | **`7.82 GB`** | `13.41 s` | `2237.5 ms` / `5938.6 ms` | `5285.7 ms` | `1.43 dk` / `8.44 dk` | — |

**Altyapı Değerlendirmesi:** HF Space ücretsiz/temel CPU katmanında FastAPI + `arq` worker + PyTorch/TFT + FinBERT + Redis yanına **`3.63 GB` `VmHWM` peak RAM** isteyen `chronos-3-base` eklemek ciddi OOM riski doğurur; GitHub Actions 4-vCPU haftalık eğitim iş akışında ise varsayılan modda tek başına doğrulama çıkarımını `0.13 dk`'dan **`17.60 dk`**'ya çıkarır. Buna karşın `chronos-3-small` bellek/hız olarak uygun olsa da kalite avantajı üretememiştir.

---

## 5. Soru 3 Bulguları: Yerleşik `aggregation` (`sum`/`max`/`min`) ve `103` Kuantil Analizi

### 5.1. `aggregation="sum"` (Causal Günlük Log-Getiri `r1`)
`c3b_agg_sum_logret` ilk yarıda (`2010–2018`) `H1_IC = -0.0194` (`consistent=False`), `Blend_ProdGate Sh4 = +0.3369` (taban `TFT_ASRO_Only +0.3371` ile aynı), `Cvx65 = +0.0430`, `Solo = +0.0405` vermiş; `Cvx65` ve `Solo` varyantlarında `ESRp = 0.0000` ile reddedilmiştir. `c3s_agg_sum_logret` ise `H1_IC = -0.0098`, `H2_IC = -0.0026` vermiştir. Log-getiri uzayında `sum` katmanı fiyat-seviyesi bilgi sinyalini yitirmektedir.

### 5.2. `aggregation="max" / "min"` (5D `MFE` / `MAE` ve Bariyer Performansı vs `Tactical 5D v7 RidgeCV`)

> **Teknik Düzeltme Notu:** `aggregation="min"` çağrısı artan fiyat kuantillerini (`q_0.001 < ... < q_0.999`) döndürdüğünden `MAE_5d = max(0, log(anchor / min(P)))` dönüşümü kuantil sırasını tersine çevirir (`raw_q[:, ::-1]` simetrik eşleme zorunludur). İlk ham akıştaki bu terslik tespit edilip tüm `6` `agg_min` varyantı düzeltilmiş sıralamayla yeniden hesaplanmıştır.

| Yöntem | `MFE OOS R²` | `MFE Spearman` | `MAE OOS R²` | `MAE Spearman` | `Target Hit` | `Inval Hit` | `Act 4bp Sh` (`PF`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`Tactical_5D_v7_RidgeCV` (Aktif)** | `-0.0199` | **`+0.1351`** | **`+0.0236`** | `+0.1689` | `0.3525` | `0.3453` | `+0.6291` (`1.5446`) |
| `c3s_close_raw` / `highlow_raw` | `-0.2772` / `-0.2151` | `+0.0498` / `+0.0587` | `-0.1959` / `-0.0436` | `+0.0089` / `+0.1058` | `0.3525` | `0.4695` / `0.3606` | `+0.6291` (`1.5446`) |
| `c3b_highlow_raw` | `-0.2049` | `+0.0894` | `-0.0468` | `+0.1273` | `0.3525` | `0.3763` | `+0.6291` (`1.5446`) |
| `c3b_highlow_cov_raw` | `-0.2091` | `+0.0918` | `-0.0307` | **`+0.1748`** | `0.3525` | `0.3503` | `+0.6291` (`1.5446`) |
| `c3l_highlow_raw` | `-0.2145` | `+0.0747` | `-0.0491` | `+0.1325` | `0.3525` | `0.3621` | `+0.6291` (`1.5446`) |
| `c3b_highlow_fold_cal` (`val Ridge`) | `-0.0170` | `+0.0436` | `-0.0459` | `+0.0560` | `0.3525` | `0.2474` | `+0.6291` (`1.5446`) |
| `c3*_blend50_ridge` (`50% RidgeCV + 50% fold_cal`) | `+0.0118` | `+0.1175` | `+0.0114..+0.0115` | `+0.1170..+0.1173` | `0.3525` | `0.2854` | `+0.6291` (`1.5446`) |

**Yorum:** Sıfır-atış `agg="max/min"` çıktıları seviye açısından ciddi yanlıdır (`OOS R² = -0.03..-0.28`). Fold-içi doğrusal kalibrasyon (`fold_cal`) yanlılığı temizlerken sıralama korelasyonunu (`Sp = +0.036..+0.058`) çökertmektedir. `blend50_ridge` altında `MFE R²`'nin `+0.0118`'e çıkması Chronos-3 sinyal gücünden değil, tüm modellerde (`c3s_close` dahil) birebir aynı değeri üreten katlanmalı val-ortalamasına büzüşme (`variance shrinkage`) etkisinden kaynaklanır ve hem `MFE/MAE` Spearman korelasyonunu düşürmekte hem `MAE OOS R²`'yi (`+0.0236` $\to$ `+0.0115`) bozmaktadır.

### 5.3. `103` Kuantil (`0.001..0.999`) vs `9q` Gaussian Ekstrapolasyonu ve `Asymmetric CQR`

| Model | Mod | `PI80` | `PI96` | `Winkler-80` | `FZ0 (α=0.10)` | `FRTB 98% İhlal` | `Acerbi-Székely Z2` | `Bayer-Dimitriadis ESRp` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `c2_uni` | `9q_gauss_extrap_raw` | `0.7770` | `0.9230` | `0.13141` | `-4.3673` | `13.20` | `-1.411` | `0.0257` (RET) |
| `c2_uni` | `native_quantiles_raw` (`21q`) | `0.7770` | `0.9575` | `0.13141` | `-4.0428` | `7.60` | `-0.739` | `0.1522` |
| `c2_uni` | `9q_gauss_extrap_cqr` | `0.8015` | `0.9540` | `0.12963` | `-6.9338` | `8.00` | `-0.127` | `0.2349` |
| `c2_uni` | `native_quantiles_cqr` | `0.8015` | `0.9625` | `0.12963` | `-4.0428` | `6.20` | `-0.074` | `0.2701` |
| `c3s_uni_def` | `native_quantiles_raw` (`103q` grid) | `0.8620` | `0.9900` | `0.13197` | `-2.4894` | `3.00` | `+6.578` | **`0.0000`** (RET) |
| `c3s_uni_clean` | `native_quantiles_cqr` | `0.8060` | `0.9715` | `0.12917` | `-3.1746` | `5.60` | `+2.574` | **`0.0000`** (RET) |
| `c3b_uni_def` | `9q_gauss_extrap_raw` | `0.8555` | `0.9555` | `0.12966` | `-4.0545` | `8.80` | `+0.329` | `0.0921` |
| `c3b_uni_def` | `native_quantiles_cqr` | `0.8175` | `0.9735` | `0.12781` | `-3.0030` | `5.00` | `+3.311` | **`0.0000`** (RET) |
| `c3b_uni_clean` | `9q_gauss_extrap_cqr` | `0.8180` | `0.9575` | `0.12830` | `-3.9696` | `7.60` | `+0.073` | **`0.0413`** (RET) |
| `c3l_uni_clean` | `native_quantiles_cqr` | `0.8085` | `0.9690` | `0.12901` | `-3.1203` | `5.60` | `+2.998` | **`0.0000`** (RET) |

Chronos-2 üzerinde yerel `0.01/0.05` kuyruk kuantilleri CQR öncesinde (`native_quantiles_raw`) `PI96` ve `ESRp` kalibrasyonunu düzeltmektedir; ancak mevcut `Asymmetric Split CQR` (`TFT_ASRO_Only`: `W80=0.12507, FRTB=8.2, Z2=+0.39, ESRp=0.5046`; `Blend_ProdGate_c2_uni`: `W80=0.12534, FRTB=7.8, Z2=+0.41, ESRp=0.4270`) bu açığı halihazırda kapatmaktadır. Chronos-3'ün `0.001..0.05` uç kuantilleri ise aşırı konzervatif/uzak kuyruklar üretip (`Z2 = +2.57..+6.58`) ES regresyonundan (`ESRp = 0.0000`) reddedilmektedir.

---

## 6. Elenen Hipotezler ve Korunan Üretim Kuralları

1. **Elendi:** `chronos-3` (`small`, `base`, `large`) ile üretimdeki `amazon/chronos-2` (`120M` tek değişkenli) değişimi (`CSCV PBO = 0.7280–0.7448`, `DSR <= 0.1835`, yüksek CPU RAM/gecikme ve ES kuyruk reddi).
2. **Elendi:** `Chronos-2` veya `Chronos-3`'e dışsal makro/fiziksel covariate enjeksiyonu (`TFT-ASRO` ile ortogonalliği aşındırır; `c2_cov_*` tamamı `2010–2018` yarısında başarısız, `phys`-bazlı `c3` modelleri `Sh4` değerini düşürür; `Tactical 5D v7` `LogLoss/Brier`'ı bozar).
3. **Elendi:** `Chronos-3` yerleşik `aggregation="sum"/"max"/"min"` (`Tactical 5D v7 RidgeCV` `MFE/MAE` sıralama gücünü iyileştiremedi).
4. **Elendi:** Chronos-3 `103` kuantil yapısının `Asymmetric Split CQR` yerine konması (`Z2 > +2.5`, `ESRp = 0.0000`).
5. **Korundu:** `foundation_prior.py` içindeki `cross_learning=False` sızıntı kalkanı, `TFT-ASRO + Chronos-2 (univariate) + EWMA-0.94/HAR-YZ-Rough + Tactical 5D v7 + Asymmetric Split CQR` mimarisi ve tüm üretim sözleşmeleri (`AGENTS.md`, `GEMINI.md`).
