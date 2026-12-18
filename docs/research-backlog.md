# CopperMind — Research & Modeling Backlog

Bu dosya, anlık üretim önceliği olmayan ancak ileride **kontrollü ve sızıntısız benchmark** ile denenmek üzere akılda tutulan model/mimari Ar-Ge fikirlerini takip eder.

## Bağlayıcı Değerlendirme ve Eleme Standardı

Hiçbir Ar-Ge adayı tek başına ham `MAE`, `Pinball` veya tek-offset `Sharpe` ile elenmez ya da üretime alınmaz. Tüm deneyler aşağıdaki dokümante edilmiş standartlara göre değerlendirilir:

- **Referans dokümanlar:**
  - [5d-forecasting-risk-cone-postmortem-and-status-20261127.md](./reports/5d-forecasting-risk-cone-postmortem-and-status-20261127.md) (Benchmark V4/V5 — 4 Kurumsal Sütun & anti-benchmarkmaxxing)
  - [tactical-5d-two-pillar-v7-audit-20261202.md](./reports/tactical-5d-two-pillar-v7-audit-20261202.md) (17.5 yıl / 8-fold / 5-offset Tactical 5D v7 denetim standardı)
  - [5d-volregime-tactical-v8-and-ci-repair-audit-20261219.md](./reports/5d-volregime-tactical-v8-and-ci-repair-audit-20261219.md) (Soft-Gated Vol-Regime Ridge, Tactical 5D v8 ve kronik CI ensemble onarımı)
- **Zorunlu kriterler:**
  1. **Sıfır Sızıntı:** Mutant gelecek-bozma testi (`max_diff == 0.00e+00`) ve batch-bağımsızlık testi (`batch_size=1 == batch_size=N`, örn. Chronos-3'te `cross_learning=False`).
  2. **Karar & Genlik Faydası (Anti-`TinyBenchmaxxing`):** `RealHit40` (`|y| >= 1.5%`), `TinyFalseHit` (`|y| >= 3.5%`), `Target Hit vs Invalidation Hit` oranı, koşulsuz 3-sınıf `LogLoss` ve `Brier` (Climatology altı).
  3. **Çoklu-Offset Ekonomik Fayda:** 5 farklı hafta-günü başlangıcında (5-weekday-offset) çakışmasız haftalık `4bp/8bp Net Sharpe`, `Profit Factor (PF)`, `MDD`, `DSR` ve `CSCV PBO`.
  4. **Risk Konisi & Kuyruk Bütünlüğü:** `FRTB GREEN`, `Acerbi-Székely Z2`, `Bayer-Dimitriadis ESR`, `FZ0`, `Christoffersen CCp`, `90% MCS`.
  5. **Rejim & Dönem Stabilitesi:** İki dönem yarısı (`2010–2018` vs `2018–2026`) Spearman IC işaret tutarlılığı ve fold bazında minimum aktif kapsama.

---

## Açık Ar-Ge Fikirleri

### 1. Chronos-3 Yerleşik `aggregation="max" / "min"` ile 5D MFE / MAE ve Bariyer Tahmini
- **Durum:** Tamamlandı / Elendi (2026-12-18 — bkz. [Chronos-3 & Covariate Denetim Raporu](./reports/chronos3-covariates-and-decision-utility-audit-20261218.md))
- **Karar & Bulgular:** Colab T4 GPU'da `chronos==3.0.0` (`small`/`base`/`large`, `cross_learning=False`) ile 17.5 yıl / 8-fold / 5-offset benchmark'ında test edildi (sıfır sızıntı `max_diff = 0.0`, `agg_min` kuantil tersliği `raw_q[:, ::-1]` ile düzeltildi). Sıfır-atış `agg="max/min"` çıktıları seviye açısından ciddi yanlı kaldı (`MFE OOS R² = -0.2049..-0.2772`, `MAE OOS R² = -0.0307..-0.1959`). Fold-içi Ridge kalibrasyonu (`fold_cal`) sıralamayı bozdu (`MFE Sp +0.0358..+0.0445`, `MAE Sp +0.0426..+0.0575`); `50%` karışım (`blend50_ridge`) ise yalnızca ortalama büzüşmesiyle `MFE R²=+0.0118` üretirken hem `MFE` hem `MAE` Spearman korelasyonunu (`+0.1351 -> +0.1175`, `+0.1689 -> +0.1171`) ve `MAE R²`'yi (`+0.0236 -> +0.0115`) düşürdü, bariyer `Active 4bp Sharpe`'ı (`+0.6291`) iyileştirmedi. Log-getirilerde `aggregation="sum"` da ilk yarı IC'de başarısız oldu (`c3b H1_IC = -0.0194`, `ESRp = 0.0000`). Mevcut `Tactical 5D v7 RidgeCV` korunuyor.

### 2. Chronos-3 (`base` 473M / `large` 1.5B) + Mühendislik/Fiziksel Covariate'ler — Colab T4 GPU Adil Benchmark
- **Durum:** Tamamlandı / Elendi (2026-12-18 — bkz. [Chronos-3 & Covariate Denetim Raporu](./reports/chronos3-covariates-and-decision-utility-audit-20261218.md))
- **Karar & Bulgular:**
  - `chronos-3` varsayılanı `cross_learning=True` kayar pencere batch'inde `max_diff = 1.3754` sızıntısı doğuruyor (`cross_learning=False` şart).
  - `chronos-3-large` (1.5B) hem `base`'in gerisinde kaldı (`ProdGate clean Sh4=+0.2717`) hem CPU bütçelerini aştı (`3015.1 MB` disk, `7.82 GB` saf CPU `VmHWM`).
  - `chronos-3-base` (473M) en temiz iki-yarı IC'yi (`c3b_uni_clean H1=+0.0887, H2=+0.0585`) verse de 98 deneme içinde `CSCV PBO = 0.7448` (`blends=0.7280`), `DSR = 0.0887` (`ProdGate def`), `RealHit40 ~ %1.7–2.5` / `TinyFalseHit > %52`, `Solo_CQR_c3b_uni_def ESRp = 0.0430 < 0.05` ve `Cvx65` / `Solo` `90% MCS(FZ0) p = 0.0000` reddi verdi. Saf CPU'da **`3.63 GB VmHWM`** (`946.8 MB` disk) ve `4`-thread GHA'da **`17.6 dk`** (150-bar val `def`) maliyeti HF Space / GHA için haklı çıkmadı.
  - `103` kuantil çıktısı (`0.001..0.999`) Chronos-3'te ekstrem uçları aşırı şişirip katı Bayer-Dimitriadis ES testinden (`ESRp = 0.0000`, `Z2 = +2.57..+6.58`) reddedildi; `Asymmetric Split CQR` (`TFT_ASRO_Only` ve `Blend_ProdGate_c2_uni`, `90% MCS` içinde `ESRp = 0.427–0.505`) korundu.

### 3. `TFT-ASRO + Chronos-2 (+ Covariates)` Birleşik (Blended) Ortogonallik Ablasyonu
- **Durum:** Tamamlandı / Elendi (2026-12-18 — bkz. [Chronos-3 & Covariate Denetim Raporu](./reports/chronos3-covariates-and-decision-utility-audit-20261218.md))
- **Karar & Bulgular:** Tek değişkenli `c2_uni` (`Spearman = -0.056` vs `tft_pure`, `-0.100` vs `tft_hb`) `TFT-ASRO`'ya ortogonaldir; ancak durağan makro/fiziksel covariate'ler (`c2_cov_macro_phys +0.058`, `c3b_cov_macro_phys +0.175`) verilince korelasyon artıp ortogonallik aşınmaktadır. Tüm `c2_cov_*` varyantları `2010–2018` yarısında negatif IC (`-0.0351..-0.0860`) vermiş ve `ProdGate` karışımında `5-offset Sharpe`'ı (`+0.3175 -> +0.0391..+0.2642`) bozmuştur. Benzer biçimde `c3b_cov_phys_clean` (`+0.0956`) ve `c3b_cov_macro_phys_clean` (`+0.2932`) `TFT_ASRO_Only` (`+0.3371`) gerisinde kalmış, `Tactical 5D v7` içine eklendiğinde de tüm foundation varyantları `LogLoss` (`1.07772 -> 1.07908..1.07997`) ve `Brier` (`0.65297 -> 0.65392..0.65459`) kalibrasyonunu kötüleştirmiştir. Üretimde tek değişkenli `amazon/chronos-2` korunuyor.

### 4. Anlık Katalizör / Olay-Şok Radarı (*Nowcast* Katmanı)
- **Durum:** Beklemede (bkz. [2026-11-27 raporu](./reports/5d-forecasting-risk-cone-postmortem-and-status-20261127.md#L142-L145))
- **Motivasyon:** Yalnızca geçmiş fiyat/makro ile ani tarife/Çin teşvik/maden grevi şoklarının ilk vuruşu öngörülemiyor; haberlerden fiyat regresyonu uydurmadan `24s/72s` olay kümesiyle şok/rejim uyarısı üretmek.

### 5. Volatilite-Rejimli Ridge Prior, Tactical 5D v8 ve Kronik CI Ensemble Onarımı
- **Durum:** Tamamlandı / Üretime Alındı (2026-12-19 — bkz. [Vol-Regime Tactical 5D v8 & CI Onarım Raporu](./reports/5d-volregime-tactical-v8-and-ci-repair-audit-20261219.md))
- **Karar & Bulgular:**
  - Son 8 haftalık TFT eğitim koşusunun 5'i `quality_gate` aşamasında geri alınmıştı; `train_mean`-centered seed filtresi (`trainer.py`, `val_pred_mean` çıkarılmadan) ve güçlü tekil TFT'yi ezen `orthogonal_anchor_fallback` sabotaj koruması (`orthogonal_light_prior_stabilizer` / `tft_standalone_strong_on_validation`, `hybrid.py`) eklendi. `quality_gate.py` (`-0.35` HAC Sharpe) korundu.
  - `Soft-Gated Volatility-Regime Ridge` (`vol_regime_temp_mult=0.45`, `low_vol_alpha=60`, `high_vol_alpha=80`, yüksek vol'de `close_sma_20_ratio`/`ret5: -1`) 5-offset standalone `Sh4`'ü `H1`'de `+0.377 -> +0.519` ve `H2`'de `+0.446 -> +0.641` (`IC +0.0846 -> +0.1360`, `MDD -46.0% -> -38.0%`) iyileştirdi.
  - `Tactical 5D v8` (`theta_z` çıkarıldı, konkav `sqrt_sigma_5d`/`sqrt_rv20_5d` + eğitim-only `p98` winsorization, legacy `v7` uyumlu) `H1` `Sh4`'ü `+0.531 -> +0.717` (`PF 1.381 -> 1.532`) ve `H2` `Sh4`'ü `+0.605 -> +0.720` (`PF 1.507 -> 1.659`, `MFE R² -0.0211 -> -0.0119`, `MAE R² +0.0231 -> +0.0349`) taşıdı; mutant sıfır sızıntı `0.0` ve `1025 passed`.
