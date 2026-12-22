# 🚨 **HIGH PRIORITY: PRODUCTION DATA DRIFT DETECTED**

### 📊 Monitoring Summary
- **Evaluation Timestamp:** `2026-12-22T10:03:28.413122+00:00`
- **Drifted Features:** **8 of 12** (66.67%)
- **Dataset Drift Threshold:** `50.0%`
- **Reference Training Samples:** `69782`
- **Production Inference Samples:** `200`

### 🔬 Statistical Drift Tests (Kolmogorov-Smirnov / chi-square)
| Feature | Test | Status | p-value | Statistic | Reference | Production |
|---|---|---|---|---|---|---|
| `lead_time` | ks_2samp | ⚠️ **DRIFT** | `0.0000` | `0.7372` | `79.75 (±85.87)` | `255.43 (±151.83)` |
| `adr` | ks_2samp | ⚠️ **DRIFT** | `0.0000` | `0.5424` | `106.62 (±51.89)` | `192.64 (±78.99)` |
| `total_nights` | ks_2samp | ⚠️ **DRIFT** | `0.0000` | `0.5789` | `3.63 (±2.74)` | `6.64 (±3.34)` |
| `total_guests` | ks_2samp | ✅ OK | `0.9564` | `0.0354` | `2.03 (±0.77)` | `1.98 (±0.70)` |
| `previous_cancellations` | ks_2samp | ✅ OK | `1.0000` | `0.0144` | `0.03 (±0.39)` | `0.01 (±0.07)` |
| `booking_changes` | ks_2samp | ⚠️ **DRIFT** | `0.0000` | `0.7438` | `0.27 (±0.71)` | `2.43 (±1.63)` |
| `total_of_special_requests` | ks_2samp | ⚠️ **DRIFT** | `0.0000` | `0.4976` | `0.70 (±0.83)` | `0.00 (±0.00)` |
| `days_in_waiting_list` | ks_2samp | ✅ OK | `1.0000` | `0.0072` | `0.73 (±9.86)` | `0.57 (±4.77)` |
| `hotel` | chi2_contingency | ✅ OK | `0.3140` | `1.0139` | `City Hotel (61%)` | `City Hotel (57%)` |
| `deposit_type` | chi2_contingency | ⚠️ **DRIFT** | `0.0000` | `7442.7773` | `No Deposit (99%)` | `Non Refund (72%)` |
| `market_segment` | chi2_contingency | ⚠️ **DRIFT** | `0.0000` | `1179.3341` | `Online TA (59%)` | `Groups (62%)` |
| `customer_type` | chi2_contingency | ⚠️ **DRIFT** | `0.0000` | `508.4500` | `Transient (82%)` | `Transient-Party (68%)` |

---
### ⚙️ Action & Continuous Training Status
⚠️ **Continuous Training Required:** Production feature distributions have deviated significantly from the baseline training distribution. Triggering automatic pipeline reproduction (`dvc repro`) and quality gate evaluation.
