# CopperMind 5D Volatilite-Rejimli Ridge Prior, Tactical 5D v8 ve Kronik CI Ensemble Onarımı Denetim Raporu

**Tarih:** `2026-12-19`  
**Hedef Dal / Uzak Depo:** `main` (`origin`)  
**Kapsam:**
- **Paket 1 (Mimari Alpha):** `Soft-Gated Volatility-Regime Ridge` ([hybrid.py](file:///d:/dev/projects/copper-mind/backend/deep_learning/calibration/hybrid.py)) + `Tactical 5D v8` ([tactical_5d.py](file:///d:/dev/projects/copper-mind/backend/deep_learning/calibration/tactical_5d.py))
- **Paket 2 (Kronik CI Fail & Ensemble Onarımı):** `train_mean`-centered seed filtresi ([trainer.py](file:///d:/dev/projects/copper-mind/backend/deep_learning/training/trainer.py)) + `orthogonal_anchor_fallback` sabotaj koruması ([hybrid.py](file:///d:/dev/projects/copper-mind/backend/deep_learning/calibration/hybrid.py))

> [!IMPORTANT]
> Bu rapor boyunca [quality_gate.py](file:///d:/dev/projects/copper-mind/backend/app/quality_gate.py) içindeki katı `-0.35` HAC `WeeklySharpe` kapısı **değiştirilmemiş ve gevşetilmemiştir**. Tüm üretim metrikleri, ablasyon karşılaştırmaları ve sıfır sızıntı mutant testleri (`max_diff == 0.0`) doğrudan güncellenen üretim fonksiyonları üzerinde doğrulanmıştır.

---

## 1. Yönetici Özeti & Karar

1. **Kronik CI Başarısızlığı Teşhisi:** Son 8 haftalık `Model: 5D Chronos-2 + TFT Weekly Training` koşusunun **5'i başarısız olup geri alınmıştır** (`49252559150` 14 Ara, `46685663754` 01 Ara, `46459058039` 30 Kas, `45279048513` 23 Kas b, `45093740702` 23 Kas a). Geçen yalnızca 3 koşu vardır (`47733915214` 07 Ara, `46935856580` 02 Ara, `46340417134` 30 Kas). Hata tek seferlik değildir: küçük test penceresindeki (`n = 115`, `23` bağımsız hafta) varyansa ek olarak, merkezlenmemiş `val_pred_pos_rate` seed elemesi ve güçlü tekil TFT'yi ezen `orthogonal_anchor_fallback` mekanizması başarısızlığı kronikleştirmiştir.
2. **Mimari Keşifler (17.5 Yıl / `master_df_17y.parquet`):**
   - **Volatilite-Rejim İşaret Terslenmesi:** Düşük volatilite rejiminde Core-6 yapısal liderlik özellikleri çalışırken, yüksek volatilite rejiminde `HG=F_close_sma_20_ratio` ve `HG=F_ret5` güçlü ortalamaya dönüş (`-1`) davranışı göstermektedir. Tek statik Ridge bu iki rejimi birbirine karıştırıp özellikle `2018–2026` yarısında IC'yi bastırmaktadır.
   - **Tactical 5D Başlık Temizliği & Konkav Ekskürsiyon Ölçeği:** Head 1B içindeki `theta_z` ölü özellik olduğu için çıkarıldı (`("z_dir", "z_phys")`). `MFE_5d`/`MAE_5d` için doğrusal `sigma_5d`/`rv20_5d` yüksek volatilitede aşırı tahmin yaptığından konkav `sqrt_sigma_5d`/`sqrt_rv20_5d` ve eğitim kesitiyle sınırlı `p98` winsorization eklendi.
3. **Üretim Sonucu:** Her iki paket de tam geriye dönük uyumluluk (statik `linear_prior`, `v7` `tactical_5d` şeması ve `val_pred_pos_rate`-only seed kayıtları dahil), 4-yol paritesi ve tam çevrimdışı test geçişiyle (`1025 passed, 22 warnings in 179.11s`) üretime alındı.

---

## 2. Haftalık TFT Eğitim Workflow'u — Kronik Fail Kök Neden Analizi

### 2.1 Son 8 Koşunun Özeti

| Tarih | Run ID | Durum | Öne Çıkan Bulgu |
| --- | --- | --- | --- |
| `2026-12-14` | `49252559150` | FAIL | `seed=137` (`pos_rate=0.957`) ve `seed=256` (`pos_rate=0.885`) elendi (`1/3`); `orthogonal_anchor_fallback` devreye girdi; `WeeklySharpe=-0.4801 < -0.35` |
| `2026-12-07` | `47733915214` | PASS | `seed=137` (`pos_rate=0.942`) elendi (`2/3`); `WeeklySharpe_hac=-0.2772` (non-overlap `+0.3652`, `DA=0.5043`, `PI80=0.8000`) |
| `2026-12-02` | `46935856580` | PASS | `seed=137` (`pos_rate=0.935`, `train_mean=+0.00124`, `val_mean=+0.00158`) elendi |
| `2026-12-01` | `46685663754` | FAIL | `quality_gate` aşamasında geri alındı |
| `2026-11-30` | `46459058039` | FAIL | `quality_gate` aşamasında geri alındı |
| `2026-11-30` | `46340417134` | PASS | Zamanlanmış koşu geçti |
| `2026-11-23` (b) | `45279048513` | FAIL | `3/3` seed; `WeeklySignCollapse` (`pred_positive_rate=0.9478, actual=0.4957`) ve `WeeklySharpe_hac=-0.3940 < -0.35` |
| `2026-11-23` (a) | `45093740702` | FAIL | `3/3` seed; `WeeklyDA=0.4380 < 0.45` ve `WeeklySharpe_hac=-0.7334 < -0.35` |

### 2.2 14 Aralık (`49252559150`) Vaka İncelemesi

- **Ensemble Seed Aşırı Elemesi (`3 -> 1`):**
  - `seed=42` (**kabul**): `val_loss=0.3164`, `val_mae/0=0.9646`, `val_mean=+0.00117`, `train_mean=+0.00027`, `pos_rate=0.777`, `corr=+0.305`
  - `seed=137` (**ret**): `val_loss=0.3250`, en iyi `val_mae/0=0.9542`, `val_mean=+0.00403`, `train_mean=+0.00320`, `pos_rate=0.957`, `corr=+0.261`
  - `seed=256` (**ret**): `val_loss=0.3206`, `val_mae/0=0.9727`, `val_mean=+0.00158`, `train_mean=+0.00186`, `pos_rate=0.885`, `corr=+0.215` (merkezlenmiş fark `val_mean - train_mean = -0.00028` olmasına rağmen ham `pos_rate=0.885 > 0.85` yüzünden elendi!)
- **`orthogonal_anchor_fallback` Sabotajı:**
  - Doğrulamada tek kalan `seed=42` aslında güçlüydü (`val_tft_da=0.6835`, `val_tft_sharpe_hac=+1.8124`, `val_tft_score=0.112082`).
  - Birincil `orth_pairs` araması doğrulama kısıtlarını geçemeyince `orthogonal_anchor_fallback` zorla `(0.60, 1.15)` ağır prior uygulayarak doğrulama performansını düşürdü: `val_tft_da 0.6835 -> 0.5827`, `val_hybrid_sharpe_hac +1.8124 -> +1.3500`, `val_score 0.112082 -> 0.194363`.
- **Test Sonucu:** `n=115` (`23` bağımsız hafta) test penceresinde `WeeklyDA=0.5043`, `PI80=0.7913`, `PI96=0.9478`, `QCross=0.0` geçerken `WeeklySharpe_hac=-0.4801 < -0.35` (`non_overlap=-0.9207`) ile reddedildi.

---

## 3. Uygulanan Üretim Değişiklikleri

| Dosya | Değişiklik Özeti | Uyumluluk / Garanti |
| --- | --- | --- |
| [hybrid.py](file:///d:/dev/projects/copper-mind/backend/deep_learning/calibration/hybrid.py) | `HIGH_VOL_LINEAR_PRIOR_FEATURES`, `HIGH_VOL_LINEAR_PRIOR_SIGNS` (`close_sma_20_ratio: -1`, `ret5: -1`, `clv_1d: -1`), `VOL_REGIME_FEATURE="realized_vol_20d"` ve `_sigmoid_np` eklendi. `fit_causal_linear_prior` (`enable_vol_regime=True`, `vol_regime_temp_mult=0.45`, `low_vol_alpha=60.0`, `high_vol_alpha=80.0`) tüm üst-düzey statik anahtarları (`version=1`, `causal_sign_guarded_ridge_v3`, `alpha=45.0`) koruyarak `vol_regime` (`low`/`high` ağırlıklı zero-intercept Ridge) bloğunu ekler. `predict_causal_linear_prior` eksik sütunda statik Ridge'e **fail-open** döner. `fit_linear_hybrid_blend` önce `orthogonal_light_prior_stabilizer` (`(0.85, 0.35)`, `(0.90, 0.25)`, `(0.75, 0.55)`, `reg_score <= tft_reg + 0.03`) merdivenini dener; eski `(0.60, 1.15)` fallback artık yalnızca `base["da"] < 0.54` ve `stats_fb["da"] >= base["da"] - 0.03` iken çalışır, aksi halde güçlü tekil TFT korunur (`tft_standalone_strong_on_validation`). | Eşik/ölçek (`log_rv_median`, `IQR × 0.45 >= 0.05`) yalnızca `[:train_end_pos - horizon]` kesitinde hesaplanır; 4-yol paritesi otomatik korunur. |
| [tactical_5d.py](file:///d:/dev/projects/copper-mind/backend/deep_learning/calibration/tactical_5d.py) | `DIRECTION_FEATURE_NAMES = ("z_dir", "z_phys")` (`theta_z` çıkarıldı), `EXCURSION_FEATURE_NAMES = ("sqrt_sigma_5d", "sqrt_rv20_5d", "z_dir_sigma", "z_phys_sigma")`. `MFE_5d`/`MAE_5d` eğitiminde `len >= 50` için eğitim-only `p98` winsorization eklendi. `version=8`, `model_family="tactical_5d_2pillar_volregime_v8_json"`, `vol_regime_enabled` yazılır. | `_build_compact_head_matrices` içinde `theta_z`, `sigma_5d`, `rv20_5d` korunduğu için tüm legacy `v7` JSON checkpoint'leri eksiksiz çalışır. |
| [trainer.py](file:///d:/dev/projects/copper-mind/backend/deep_learning/training/trainer.py) | `_evaluate_seed_member_stats` strictly-causal `val_centered_pos_rate = mean((val_med - train_med_mean) > 0)` metriğini döndürür (`val_pred_mean` çıkarılmaz). `_filter_ensemble_members` mevcut ve sonluysa bu merkezlenmiş oran üzerinden `hard_collapse` / `soft_skew` kapılarını uygular, log satırına `centered_pos` eklendi. `hybrid_blend.get("reason") == "tft_standalone_strong_on_validation"` durumunda eski Theta fallback atlanır. | `val_centered_pos_rate` olmayan legacy seed sözlükleri otomatik olarak `val_pred_pos_rate`'e düşer. |
| [test_tactical_5d_paket_a.py](file:///d:/dev/projects/copper-mind/backend/tests/test_tactical_5d_paket_a.py) | `v8` ve 2-özellikli `dir_*` doğrulamaları güncellendi; legacy `v7` uyumluluk + `vol_regime` mutant sıfır sızıntı testi eklendi. | Tüm eski ve yeni senaryolar yeşil. |
| [test_iter10_wide_and_cqr.py](file:///d:/dev/projects/copper-mind/backend/tests/test_iter10_wide_and_cqr.py) | `vol_regime` işaret kısıtı (`-1`), JSON roundtrip, mutant sıfır sızıntı ve `realized_vol_20d` düşürüldüğünde fail-open testi eklendi. | Yeşil. |
| [test_trainer_weekly_evaluation.py](file:///d:/dev/projects/copper-mind/backend/tests/deep_learning/test_trainer_weekly_evaluation.py) | Güçlü TFT sabotaj önleme (`orthogonal_light_prior_stabilizer` + sıkı `max_da_degradation=0.01` altında `tft_standalone_strong_on_validation`) ve `train_mean`-centered seed filtresi testi eklendi. | Yeşil. |

---

## 4. 14 Yıllık Walk-Forward Üretim Doğrulaması (`master_df_17y.parquet`)

### 4.1 Standalone Linear Prior (`train_end_pos=ts`, 5-Offset Çakışmasız)

| Dönem | Varyant | Spearman IC | DA | 5-Off Sh4 `[min, max]` | 5-Off Sh8 | PF | MDD |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `H1 (2013-2018)` | `Static_Core6` | `+0.1009` | `0.538` | `+0.377 [-0.03, +0.63]` | `+0.282` | `1.147` | `-27.0%` |
| `H1 (2013-2018)` | `SoftVR_t0.50` | `+0.1092` | `0.550` | `+0.471 [+0.17, +0.95]` | `+0.369` | `1.187` | `-24.9%` |
| `H1 (2013-2018)` | **`SoftVR_t0.45_prod`** | **`+0.1101`** | **`0.551`** | **`+0.519 [+0.20, +0.95]`** | **`+0.415`** | **`1.207`** | **`-25.2%`** |
| `H2 (2018-2026)` | `Static_Core6` | `+0.0846` | `0.518` | `+0.446 [+0.15, +0.94]` | `+0.373` | `1.197` | `-46.0%` |
| `H2 (2018-2026)` | `SoftVR_t0.50` | `+0.1341` | `0.537` | `+0.621 [+0.41, +1.14]` | `+0.550` | `1.282` | `-38.0%` |
| `H2 (2018-2026)` | **`SoftVR_t0.45_prod`** | **`+0.1360`** | **`0.538`** | **`+0.641 [+0.42, +1.27]`** | **`+0.570`** | **`1.296`** | **`-38.0%`** |

*(Not: Tactical 5D'nin `val_len=156` eğitim boşluğu ve volatilite-ölçekli pozisyonlarıyla karşılaştırıldığında da `H2` içinde `Static IC=+0.0741, Sh4=+0.324 [-0.06, +0.77], MDD=-43.8%` değerinden `SoftVR IC=+0.1281, Sh4=+0.499 [+0.25, +1.18], MDD=-37.2%` değerine iyileşme korunmuştur.)*

### 4.2 Tactical 5D End-to-End (`v7 Baseline` vs `v8 Prod` JSON Roundtrip)

| Dönem | Varyant | LL (clim) | Br (clim) | Cov `(min)` | ActDA | RH40 | Tiny | MFE R² `(Sp)` | MAE R² `(Sp)` | Tgt / Inv | 5-Off Sh4 `[min, max]` | Sh8 | PF | MDD |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `H1 (2013-2018)` | `v7_Prod_Baseline` | `1.08383 (1.08487)` | `0.65679 (0.65792)` | `0.361 (0.108)` | `0.558` | `0.566` | `0.000` | `+0.0085 (+0.179)` | `+0.0092 (+0.175)` | `0.284 / 0.366` | `+0.531 [+0.14, +0.87]` | `+0.447` | `1.381` | `-19.1%` |
| `H1 (2013-2018)` | **`v8_Prod`** | `1.08471 (1.08487)` | `0.65751 (0.65792)` | **`0.391 (0.220)`** | **`0.576`** | **`0.580`** | `0.000` | **`+0.0098 (+0.177)`** | **`+0.0172 (+0.186)`** | `0.296 / 0.375` | **`+0.717 [+0.29, +1.32]`** | **`+0.621`** | **`1.532`** | **`-17.6%`** |
| `H2 (2018-2026)` | `v7_Prod_Baseline` | `1.07926 (1.09027)` | `0.65405 (0.66144)` | `0.316 (0.168)` | `0.573` | `0.578` | `0.013` | `-0.0211 (+0.135)` | `+0.0231 (+0.169)` | `0.343 / 0.347` | `+0.605 [+0.34, +0.75]` | `+0.546` | `1.507` | `-17.7%` |
| `H2 (2018-2026)` | **`v8_Prod`** | `1.08055 (1.09027)` | `0.65494 (0.66144)` | **`0.351 (0.272)`** | **`0.587`** | **`0.579`** | `0.024` | **`-0.0119 (+0.145)`** | **`+0.0349 (+0.178)`** | `0.318 / 0.382` | **`+0.720 [+0.42, +1.30]`** | **`+0.659`** | **`1.659`** | **`-17.3%`** |

> [!NOTE]
> `H2` koşulsuz 3-sınıf `LogLoss` (`1.07926 -> 1.08055`) hâlâ climatology (`1.09027`) oldukça altındadır. Ayrıştırmada yön başlığı `Head1B_Dir` (`0.68493 -> 0.68224`) iyileşirken, breakout başlığı `Head1A_Brk` (`0.57886 -> 0.57938`) ihmal edilebilir düzeyde kaymıştır. Ayrıca en düşük fold aktif kapsaması `H1`'de `0.108 -> 0.220` ve `H2`'de `0.168 -> 0.272` seviyesine yükselerek tekil dönem kuraklığı azalmıştır.

### 4.3 Sıfır Sızıntı Mutant Testi & Birim Test Paketi

- **17.5y Gelecek-Bozma (Mutant) Testi** (`train_end_pos` sonrası tüm sayısal sütunlar `× 2.5` bozulup yeniden eğitildi):
  - `linear_prior max_diff = 0.0`
  - `p_bull max_diff = 0.0`
  - `mfe_5d max_diff = 0.0`
- **Tam Çevrimdışı Backend Pytest:** `py -3 -m pytest tests/ -v -m "not online"` → **`1025 passed, 22 warnings in 179.11s`** (`exit code 0`).
