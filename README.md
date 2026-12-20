# DataMining_FinalProject

**這間房開價合理嗎？以實價登錄資料探勘雙北租金行情與異常物件**

Data Mining 期末專題（第 2 組：吳承軒、葉承翰、周妤、巫佳祐）。以內政部實價登錄雙北租賃成交資料（2023/07–2026/08，清理後 114,907 筆）為核心，結合門牌級地理定位與交通／醫療／學區空間圖資，建立合理租金預測模型、偵測異常物件、劃分租屋市場分群，並提供可即時推論的 Streamlit 租金合理性檢查工具。

## 主要結果

| 研究問題 | 方法 | 結果 |
| --- | --- | --- |
| 1. 哪些條件最影響租金 | SHAP | 坪數、行政區、社宅包租代管與微區位交通機能影響最大；控制其他條件後，社宅包租代管物件每坪平均低約 24%（為相關性，社宅物件本身與一般物件不同，不能解讀為因果） |
| 2. 合理租金是多少 | 線性迴歸 vs Random Forest vs XGBoost（逐步加入空間與生活機能特徵） | 最終模型為 **Model B＋生活機能（83 特徵）**：XGBoost 2026Q3 測試集 **MAPE 11.38%、R² 0.891、80% 區間覆蓋 81.0%**（原始基準 13.0%），app 即採用此模型 |
| 3. 哪些物件偏離行情 | 模型殘差 robust z＋Isolation Forest＋同路段行情 | 明顯偏貴 697 筆、明顯划算 2,558 筆；偏貴多與面積登錄、租金含費用有關，划算集中在社宅 |
| 4. 雙北租屋市場類型 | 行政區 K-means（bootstrap 等穩健性檢查）；延伸：SHAP 區位溢價＋空間相連分群 | 行政區層級為高租金蛋黃區、都會蛋白區、平價通勤區 3 類＋三芝、萬里離群區；控制物件條件後，雙北可分成由內而外 6 個租屋次市場（區位溢價 +31% 到 −33%），30 區中有 13 區被切成 2 個以上次市場 |

**模型演進：** 先以 **Model B**（原始特徵＋交通／醫療／學區與交互，66 特徵）確立空間特徵的效果，下方「模型演進與實驗紀錄」記錄這段主線實驗。最後再加入 OpenStreetMap 生活機能特徵（餐飲、便利商店、超市、市場、藥局、銀行，共 17 項）：在同一環境下，XGBoost 2026Q3 測試集 MAPE 由 11.61% 降為 **11.38%**、R² 由 0.887 升為 **0.891**，季度滾動驗證的四季誤差也全部下降，因此成為**最終模型**與 app 使用的模型（詳見 `change.md` 第六節）。

另附**租金合理性檢查工具（Streamlit）**：附全寬互動地圖（可收合圖層選單、拖曳瀏覽、「在這裡估價」、搜尋紀錄），支援依「地圖點選／路段／鄰近捷運站／全區典型位置」即時計算周邊捷運、高鐵、教學醫院與額滿學區空間特徵，輸出合理租金區間、偏貴／合理／划算判斷、周邊機能與生活機能摘要、SHAP 漲跌原因與近一年相似成交。

## 專案流程圖

### 系統架構

黃色是資料來源，紫色是事先做好的分析，綠色是網站功能，灰色虛線是沒有放上網站的部分。

```mermaid
%%{init: {"look":"classic","theme":"default","flowchart":{"curve":"basis","wrappingWidth":400,"nodeSpacing":45,"rankSpacing":45}}}%%
flowchart TB
  subgraph SRC["資料來源：公開資料"]
    D1[("實價登錄租賃<br/>159,315 筆")]
    D2[("車站、醫院<br/>學校")]
    D3[("OpenStreetMap<br/>生活機能店家")]
  end
  subgraph OFF["事先做好的分析：Python"]
    P1["清理資料<br/>剩 114,907 筆"]
    P2["門牌轉座標<br/>計算位置特徵"]
    P3["基準模型 XGBoost<br/>35 個特徵"]
    P4["最終模型 XGBoost<br/>83 個特徵"]
    P5["行政區分群<br/>K-means"]
    P6["異常偵測<br/>模型誤差＋Isolation Forest"]
  end
  subgraph WEB["租金健檢網站：Streamlit"]
    W1["選位置、填物件條件"]
    W2["即時湊齊 83 個特徵"]
    W3["估計租金與合理區間"]
    W4["SHAP 說明原因"]
    W5["近一年相似成交"]
    W6["行政區市場類型"]
  end
  U(["使用者"])
  R(["看到估價結果"])
  Q["寫進報告與簡報<br/>沒有放上網站"]
  D1 --> P1
  D2 --> P2
  D3 --> P2
  P1 --> P2
  P1 --> P3
  P1 --> P5
  P1 --> P4
  P2 --> P4
  P3 --> P6
  U --> W1
  W1 --> W2
  P2 --> W2
  W2 --> W3
  P4 --> W3
  W3 --> W4
  W1 --> W5
  P1 --> W5
  W1 --> W6
  P5 --> W6
  W3 --> R
  W4 --> R
  W5 --> R
  W6 --> R
  P6 -.-> Q
  class D1,D2,D3 data
  class P1,P2,P3,P4,P5,P6 work
  class Q off
  class W1,W2,W3,W4,W5,W6 web
  class U,R user
  classDef data fill:#FEF0C3,stroke:#B45309,color:#78350F
  classDef work fill:#ECE9FE,stroke:#8B74D6,color:#333333
  classDef web fill:#D1FAE5,stroke:#047857,color:#064E3B
  classDef off fill:#F3F4F6,stroke:#6B7280,color:#374151,stroke-dasharray:5 5
  classDef user fill:#FFFFFF,stroke:#333333,color:#333333
  style SRC fill:#FFFDF5,stroke:#D6C88A
  style OFF fill:#FAF9FF,stroke:#C4B8EC
  style WEB fill:#F4FDF9,stroke:#8CCDB4
```

### 網站估價的判斷流程

「1.5 公里內有成交物件」只在地圖上按「在這裡估價」時檢查；SHAP 列出的 8 個條件是合併後的條件（例如所有交通特徵算一項）。

```mermaid
%%{init: {"look":"classic","theme":"default","flowchart":{"curve":"basis","wrappingWidth":400,"nodeSpacing":45,"rankSpacing":45}}}%%
flowchart TD
  A(["使用者選位置、填物件條件"]) --> B{"用地圖選位置？"}
  B -->|"否：路段、捷運站<br/>或行政區"| D["取得位置座標"]
  B -->|是| C{"1.5 公里內<br/>有成交物件？"}
  C -->|有| D
  C -->|沒有| S["不估這個位置<br/>提醒移到有住宅的地方"]
  S -->|重新選位置| A
  D --> E["湊齊 83 個特徵<br/>使用者填 22 個，程式補 61 個"]
  E --> F["XGBoost 估計每坪月租<br/>再乘上坪數"]
  F --> G["算出約 80% 的合理區間"]
  G --> H{"有填開價？"}
  H -->|沒有| N["只顯示估計租金<br/>與合理區間"]
  H -->|有| I{"開價高於<br/>區間上限？"}
  I -->|是| R1["偏貴"]
  I -->|否| J{"開價低於<br/>區間下限？"}
  J -->|是| R2["划算"]
  J -->|否| R3["合理"]
  N --> X["SHAP 列出影響租金<br/>最大的 8 個條件"]
  R1 --> X
  R2 --> X
  R3 --> X
  X --> K{"近一年有<br/>相似成交？"}
  K -->|有| Y["列出相似成交<br/>與月租中位數"]
  K -->|沒有| Z["提醒估計的<br/>不確定性較高"]
  Y --> END(["附上使用限制"])
  Z --> END
  class A,B,C,D,E,F,G,I,J,X,K base
  class H gate
  class S stop
  class N,R1,R2,R3,Y,Z,END ok
  classDef base fill:#ECE9FE,stroke:#8B74D6,color:#333333
  classDef gate fill:#FEF0C3,stroke:#B45309,color:#78350F
  classDef stop fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef ok fill:#D1FAE5,stroke:#047857,color:#064E3B
```

其他流程圖（專題流程、特徵來源、模型訓練）見 [workflow_mermaid.md](workflow_mermaid.md)。

---

## 模型演進與實驗紀錄

### 核心結論

| 評估項目 | Baseline（原始 35 特徵） | **Model B（+交通／醫療／學區＆交互，66 特徵）** | 改善幅度 |
| :--- | :---: | :---: | :---: |
| **Random Forest（2026Q3 測試集）** | MAE 2,682 元｜MAPE 12.90%｜R² 0.8481 | **MAE 2,261 元｜MAPE 10.80%｜R² 0.8817** | **MAPE -2.10 pp｜MAE -421 元** |
| **XGBoost（2026Q3 測試集）** | MAE 2,588 元｜MAPE 12.97%｜R² 0.8687 | **MAE 2,357 元｜MAPE 11.70%｜R² 0.8844** | **MAPE -1.27 pp｜R² +0.0157** |
| **4-Fold 季度滾動驗證（2025Q3–2026Q2）** | RF 13.81%｜XGB 13.61% | **RF 11.73%｜XGB 12.30%（R² 0.8894）** | **MAPE -2.08 pp（RF）／-1.31 pp（XGB）** |

> **一句話總結：** 坪數、行政區與社宅仍是影響租金最大的單一因素；在此之上，加入**門牌級微區位**（距離捷運、醫院、明星學區多近）讓 XGBoost 測試集 MAPE 由 12.97% 降到 11.70%，但個別空間特徵的影響都不大，效果來自多個特徵的累積。相較之下，粗粒度的總經指標與行政區人口月資料在三年資料期間內反而容易造成樹模型過擬合。
>
> **關於數字：** 本節與下方總覽表的 Baseline、Model B 及多模態實驗由組員在 Windows 環境執行；生活機能比較（L1、L2）在 macOS 環境執行。同一個 Model B 在兩個環境的 XGBoost 結果略有差異（MAPE 11.70% vs 11.61%、R² 0.8844 vs 0.8871），特徵與超參數完全相同，差異來自執行環境。比較生活機能的效果時，一律用同一環境的數字（11.61% → 11.38%）。

### 五階段實驗歷程

#### 階段一：外部空間圖資建置與門牌精準定位
原本的建模資料僅包含「行政區」層級，無法區分同行政區內「捷運旁」與「郊區」的價差。我們先建置三大外部設施圖資（皆經內政部國土測繪中心 `TOWN_MOI` 行政區界線 100% 幾何驗證），並將全數 **114,907 筆**租賃案件對位至精確建築物座標：

1. **軌道交通站點（`taipei_newtaipei_transit_stations.csv`，共 197 站）**：整合臺北捷運（109 站，含 2026 年通車之 R01 廣慈/奉天宮）、新北捷運（26 站，含環狀線與 2026 年通車之三鶯線 LB01–LB12）、輕軌（23 站，淡海／安坑輕軌）、桃園機場捷運（7 站，雙北境內 A1–A6、A9）、高鐵（3 站，南港／台北／板橋）、臺鐵（29 站，含 2024 年通車之鳳鳴站）。
2. **醫學中心與教學醫院（`taipei_newtaipei_hospitals.csv`，共 41 實體院區）**：依衛福部醫院評鑑與健保署特約名錄整理，含醫學中心 14 院區（含 2024 年升格之台北慈濟、雙和醫院）、區域教學醫院 23 院區（含北市聯醫 6 院區與新北聯醫 2 院區）、地區教學醫院 4 家。
3. **滿額國中小、明星高中與知名大專院校（`taipei_newtaipei_schools.csv`，共 140 筆）**：依雙北教育局最新額滿名單、基北區會考指標與教育部學校名錄整理，含滿額國小 43 校、滿額國中 34 校、明星高中 30 校、知名大專院校 33 校區。
4. **官方門牌級地理定位（`rentals_geocoded.csv`，114,907 筆，0 缺漏）**：串接臺北市與新北市政府官方「門牌位置數值資料」（TWD97 `EPSG:3826` 公尺座標）：**98.50%（113,185 筆）精確對位至門牌建築物**，其餘 0.58% 採同路段回退、0.92% 採行政區中心回退。

#### 階段二：四階段空間特徵工程與模型基準測試
- **程式與資料：** `src/spatial_features.py`、`src/model_spatial.py` → `data/processed/rentals_features.csv`（88 欄，新增特徵全數 0 缺漏）。
- **特徵設計重點（統一於 TWD97 公尺座標運算，步行距離＝直線距離 × 1.25）：**
  - **交通節點：** 捷運步行距離與截斷距離（≤800m）、350m 核心圈、350–700m 次核心圈、800m 站點密度、轉乘樞紐標記、臺鐵距離、高鐵核心／通勤圈與旅運權重指標。
  - **醫療甜甜圈效應：** 醫院 0–200m 急診嫌惡折價帶（`hosp_donut_penalty`）、200–1000m 醫護步行黃金帶（`hosp_golden_ring`）、教學醫院 1500m 通勤廊帶、醫學中心距離。
  - **明星學區與大學：** 額滿國小 100m 鐘聲帶 vs. 100–500m 黃金陪讀帶、額滿國中學區標記（`in_top_jh_zone`）、明星高中與大專院校 500m／1000m 圈。
  - **領域交互作用項：** 額滿國中老屋設籍套利、國小陪讀電梯家庭宅、輪班醫護品質溢價、學生／實習醫護微型套房單坪溢價、捷運核心小宅溢價。
  - **Out-of-Fold 空間平滑（階段 4）：** 嚴防資料洩漏之 5-fold OOF 半徑 500m 同出租型態租金中位數與相對坪數比。
- **關鍵驗證發現：**
  - **誤差明顯下降：** Model B 使 Random Forest 測試集 MAPE 從 **12.90% 降至 10.80%**，XGBoost 從 **12.97% 降至 11.70%**（R² 達 **0.8844**）。
  - **空間泛化檢核（1km × 1km Spatial GroupKFold）：** 在完全未見過的地理網格上，XGBoost（MAPE 16.13%、R² 0.8042）明顯優於 Random Forest（MAPE 17.34%、R² 0.7732）。
  - **SHAP 方向檢核：** 「醫院甜甜圈效應」（`hosp_donut_penalty` -0.04%，n=48；`hosp_golden_ring` +0.08%）與國小陪讀電梯家庭宅溢價（`feat_elem_family` +0.68%，n=81）的方向與假設一致，但影響都在 1% 以內、樣本也少，只能說「方向相符」，不足以視為驗證。

#### 階段三：年度與季度時間序列探索（EDA）
- **程式與圖表：** `src/plot_quarterly_scatter.py` → `reports/figures/eda_09_quarterly_unit_rent_scatter.png`、`eda_10_quarterly_monthly_rent_scatter.png`。
- **主要市場規律：**
  1. **每坪租金上漲，但大部分來自物件組成改變：** 2023Q3 至 2026Q3 間，全部出租型態合計的每坪月租中位數，臺北市上漲 **+22.1%**（1,268 → 1,549 元/坪），新北市上漲 **+15.3%**（739 → 852 元/坪）。但同期臺北市套房比例由 37% 升到 54%、坪數中位數由 19.6 坪縮到 13.9 坪，而套房每坪本來就比較貴。只看整戶出租，臺北市每坪只漲 **+3.4%**（1,070 → 1,106 元），新北市 **+9.8%**（697 → 765 元）。總月租金大致持平（北市維持 20k–22k），所以比較貼切的說法是「市場往小坪數套房移動」，而不是同一種房子漲了兩成。
  2. **季度循環規律：** 每年呈現「Q1 春節量縮低檔 → Q2–Q3 旺季走高 → Q4 回檔」的穩定波動。
  3. **Q3 學生套房結構效應：** 臺北市每年 Q3 的套房比例跳升至 **47.9%**、中位坪數縮至 **16.14 坪**（Q1 為 19.51 坪），造成「每坪單價創高、總月租金卻降至全年最低（20.0k）」的反向現象。

#### 階段四：五步驟時序樹模型實驗與消融測試（Ablation Study）
- **程式與報告：** `src/model_spatiotemporal.py` → `reports/model_spatiotemporal_results.txt`。
- **測試內容：** 實作（1）線性去趨勢外推（Hybrid Detrending）、（2）週期性季節特徵與時空交互、（3）嚴格過去 12 個月空間 KNN 與滯後行情、（4）18 個月半衰期時間衰減權重、（5）4-Fold 季度滾動擴展驗證（Walk-Forward CV）。
- **關鍵發現（消融實驗解讀）：**
  - 完整五步驟（Model C）雖將 2026Q3 的系統性低估偏差大減 **50%–78%**（RF 偏差由 -2.98% 縮至 **-0.66%**；XGB 由 -2.16% 縮至 **-1.11%**），但整體 MAPE 反而略升（RF 10.80% → 12.33%、XGB 11.70% → 12.28%）。
  - 逐項拆解顯示：僅「週期性季節特徵與時空交互」可微幅改善 XGBoost 所有指標（MAPE 11.70% → **11.61%**、R² 0.8844 → **0.8850**）；而過去 12 個月 KNN（+0.30 pp，早期歷史稀疏造成分布偏移）、單一城市線性去趨勢（+0.17 pp）與 18 個月時間衰減（+0.11 pp）均為扣分項。

#### 階段五：人口遷徙與總經多模態實驗
- **新建外部資料（2023-07 至 2026-08 共 38 個月，核心欄位 0 缺漏）：**
  - `taipei_newtaipei_population_migration.csv`（41 區 × 38 月 = 1,558 列，來源：內政部戶政司 API ＋ 臺北市政府民政局 ODS）。
  - `taipei_newtaipei_macro_indicators.csv`（雙北 × 38 月 = 76 列，來源：央行五大銀行房貸利率 ODS、主計總處薪資表 6 ODS、新北市物價統計月報 PDF ＋ 臺北市房租年增率基準）。
  - `taipei_newtaipei_pop_macro_integrated.csv` 與 `rentals_features_multimodal.csv`（114,907 列 × 108 欄）。
- **程式與報告：** `src/model_multimodal.py` → `reports/model_multimodal_results.txt`。
- **關鍵發現（經 SHAP 實證）：**
  - 將滯後 1 個月之人口遷徙（M1）、總經指標（M2）或兩者合併（M3）直接加入 Model B，**不論在 Walk-Forward CV 或 2026Q3 測試集均未超越 Model B**（XGBoost Walk-Forward R² 更從 0.8894 掉至 0.8378）。
  - **SHAP 診斷：** `salary_mean_10k`（±3.68%）與 `salary_median_10k`（±2.55%）看似重要，但因 2 縣市 × 3 年度僅有 **6 個獨立數值**，樹模型實質上是將薪資當成「`(縣市, 年份)` 的記憶標籤」而過擬合；而行政區人口與遷徙因同區同月皆同值，資訊已被 `行政區` 與精細的門牌 POI 距離覆蓋。
  - 若使用**房租指數平減目標（M4）**取代直接投入總經欄位，可明顯修復 R²（0.8378 → 0.8844）並降低低估偏差（-1.85%），但整體精度仍略遜於簡潔的 Model B。

### 全實驗模型表現總覽

| 實驗方案 | 特徵數 | 模型 | Walk-Forward MAE | Walk-Forward MAPE | Walk-Forward R² | 2026Q3 測試 MAE | 2026Q3 測試 MAPE | 2026Q3 測試 R² |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **A. Baseline（原始特徵）** | 35 | Random Forest | 2,865 元 | 13.81% | 0.8494 | 2,682 元 | 12.90% | 0.8481 |
| **A. Baseline（原始特徵）** | 35 | XGBoost | 2,761 元 | 13.61% | 0.8712 | 2,588 元 | 12.97% | 0.8687 |
| **B. + 交通／醫療／學區＆交互** | **66** | **Random Forest** | **2,459 元** | **11.73%** | 0.8822 | **2,261 元** | **10.80%** | 0.8817 |
| **B. + 交通／醫療／學區＆交互** | **66** | **XGBoost** | 2,503 元 | 12.30% | **0.8894** | 2,357 元 | 11.70% | **0.8844** |
| **B + 階段 4 OOF 500m KNN** | 69 | Random Forest | — | — | — | 2,312 元 | 11.10% | 0.8808 |
| **B + 階段 4 OOF 500m KNN** | 69 | XGBoost | — | — | — | 2,356 元 | 11.69% | 0.8838 |
| **C. 五步驟時空模型** | 81 | Random Forest | 2,607 元 | 13.09% | 0.8800 | 2,446 元 | 12.33% | 0.8784 |
| **C. 五步驟時空模型** | 81 | XGBoost | 2,579 元 | 12.89% | 0.8867 | 2,433 元 | 12.28% | 0.8811 |
| **M1. B + 人口與遷徙** | 75 | Random Forest | 2,650 元 | 12.85% | 0.8727 | 2,440 元 | 11.82% | 0.8722 |
| **M1. B + 人口與遷徙** | 75 | XGBoost | 2,587 元 | 12.78% | 0.8844 | 2,418 元 | 12.05% | 0.8780 |
| **M2. B + 總經指標（直接特徵）** | 75 | Random Forest | 2,616 元 | 12.42% | 0.8672 | 2,318 元 | 11.16% | 0.8808 |
| **M2. B + 總經指標（直接特徵）** | 75 | XGBoost | 2,699 元 | 12.83% | 0.8489 | 2,401 元 | 11.83% | 0.8830 |
| **M3. B + 完整多模態（直接特徵）** | 84 | Random Forest | 2,718 元 | 12.98% | 0.8611 | 2,430 元 | 11.83% | 0.8741 |
| **M3. B + 完整多模態（直接特徵）** | 84 | XGBoost | 2,767 元 | 13.13% | 0.8378 | 2,459 元 | 12.11% | 0.8758 |
| **M4. B + 人口 + 房租指數平減** | 75 | Random Forest | 2,606 元 | 12.81% | 0.8762 | 2,387 元 | 11.70% | 0.8771 |
| **M4. B + 人口 + 房租指數平減** | 75 | XGBoost | 2,577 元 | 12.80% | 0.8844 | 2,428 元 | 12.12% | 0.8795 |
| *B（macOS 重跑，對照用）* | 66 | XGBoost | 2,511 元 | 12.31% | 0.8891 | 2,336 元 | 11.61% | 0.8871 |
| **L2. B + 生活機能（最終模型）** | **83** | Random Forest | — | — | — | **2,206 元** | **10.44%** | 0.8816 |
| **L2. B + 生活機能（最終模型）** | **83** | **XGBoost** | **2,433 元** | **11.91%** | **0.8944** | 2,298 元 | 11.38% | **0.8908** |

> L2 與「B（macOS 重跑）」兩列來自 `reports/model_life_results.txt`（同一環境），其餘來自組員環境；L2 的 Random Forest 未做季度滾動驗證。

### 為何以 `Model B（+ 交通／醫療／學區＆交互特徵）` 為主線，最後再加入生活機能？

1. **在五階段實驗中誤差最低**：不論在 4-Fold 季度滾動驗證（2025Q3–2026Q2）或 2026Q3 最新測試集，Model B 的 MAPE／MAE 都低於 Baseline、時空模型與多模態方案（Random Forest 測試集 **10.80%／2,261 元**，較 Baseline 降 **2.10 pp**），XGBoost 的 R² 也最高（滾動驗證 **0.8894**、測試集 **0.8844**）。之後只有加入生活機能（L2）能再進一步降低誤差，所以最終模型是 Model B＋生活機能。
2. **對應租屋市場的「微區位」定價邏輯**：雙北租金差異高度取決於同行政區內的細微距離（捷運步行 350m vs. 1km、醫院 200m 嫌惡帶 vs. 黃金圈、額滿學區內外）。相較之下，僅有 6–38 個獨立數值的縣市級總經指標與行政區人口月資料粒度過粗，放進樹模型反而稀釋有效切分並引發過擬合。
3. **不依賴歷史成交，沒有冷啟動問題**：相較於近 12 個月滾動空間 KNN（早期歷史樣本不足導致分布偏移）或時間衰減權重（犧牲有效樣本量），Model B 的空間 POI 與交互特徵只由物件位置計算，不使用租金本身，114,907 筆資料全數可算、沒有缺漏。
4. **解釋清楚、適合實務部署**：特徵都有直觀的生活意義；部署到 Streamlit 檢查工具時，只需要物件位置與屋況就能即時推論，不需等待滯後發布的政府總經月報。實測一次完整估價（特徵計算、預測、SHAP 解釋與相似成交）約 **0.03 秒**（macOS，模型載入後）。

> **RF vs. XGBoost 搭配說明：** 只看 MAPE，Random Forest 較低（Model B 10.80%、加生活機能後 10.44%）；線上推論工具（`app.py`）採用 **XGBoost（`models/xgb_rent_model_life.joblib`，Model B＋生活機能）**，因為它的 R² 較高（0.891）、在沒見過的地理網格上泛化較好（1km Spatial GroupKFold MAPE 16.13% vs. RF 17.34%），而且 SHAP 解釋速度快。

---

## 租屋市場分群

### 行政區分群（`src/cluster.py` → `reports/cluster_results.txt`）

每個行政區彙整 8 個特徵（整戶／套房每坪月租、屋齡、坪數、套房比例、社宅比例、電梯與傢俱比例），標準化後用 K-means 分群。

- **選 k：** Elbow 轉折點是 k=4。其中第 4 群只有三芝、萬里 2 區，所以結果寫成「3 種市場類型＋離群區」：
  - 高租金蛋黃區：北市核心 6 區
  - 都會蛋白區：北市外圍＋三重、永和、中和、板橋，共 10 區
  - 平價通勤區：新北 14 區
- **未分群：** 烏來、石碇、石門、金山成交不足 100 筆；瑞芳沒有套房成交，無法計算套房租金。
- **穩健性檢查：**
  - 拿掉離群區重跑，3 種類型完全不變（ARI 1.00）；
  - 拿掉兩個租金特徵、只看屋況與市場結構，仍分出幾乎相同的結果（ARI 0.93），分群不只是在排租金高低；
  - 各區內重抽成交資料 200 次，一致性平均 0.96，只有新莊區位於兩群交界。
- **限制：** 只有 32 個行政區當樣本。整份資料 68.6% 是社宅包租代管，「社宅比例」主要反映北市和新北的差異。

### 延伸：控制物件條件後的租屋次市場（`src/cluster_submarket.py` → `reports/cluster_submarket_results.txt`）

行政區分群會混到物件組成（某區每坪租金高，可能只是套房多）。這裡改問「同樣的房子，放在哪裡會比較貴」：

1. 用 app 模型的 SHAP，把每筆成交的「行政區＋交通／醫療／學區＋生活機能」貢獻加總，得到**區位溢價**；
2. 彙整到 1 km 網格，保留成交 ≥ 30 筆的格子（352 格，涵蓋 98.5% 的案件）；
3. 用**空間相連分群**（相鄰格子才能合併的 Ward 分群）劃出租屋次市場。

| 次市場 | 主要區域 | 區位溢價 |
| :--- | :--- | ---: |
| 1 | 北市核心：中山、大安、信義、大同、松山 | +31% |
| 2 | 內環：三重、永和、萬華、文山，以及板橋、新店、內湖的一部分 | +10% |
| 3 | 外環：中和、板橋、新莊、蘆洲、土城 | 0% |
| 4 | 汐止 | −10% |
| 5 | 新北西南外圍：三峽、五股、鶯歌、樹林、泰山 | −17% |
| 6 | 淡水、八里 | −33% |

- **同一行政區內差異很大：** 區內最貴與最便宜的格子，區位溢價平均差 19 個百分點（士林 49、北投 39、新店 34）。微區位部分的變異是行政區本身的 4 倍。
- **次市場比行政區更能描述地段差異：** 同樣 3 群時，次市場可解釋 83.5% 的區位溢價差異，行政區分群只有 70.6%；6 個次市場（93.0%）已超過直接用 30 個行政區（91.0%）。
- **行政區界線會切開市場：** 30 區中有 13 區橫跨 2 個以上次市場，例如士林一半屬於北市核心、一半屬於內環。
- **限制：** 換成 500 m 或 2 km 格子時，區位溢價地圖幾乎不變（r = 0.98–0.99），但次市場界線會移動（ARI 0.45–0.61），應視為近似劃分。SHAP 是以全部資料訓練的模型做的描述性拆解。

---

## 結論

1. **租金主要由物件本身決定，地段是第二層。** 坪數、出租型態、行政區與是否為社宅包租代管決定了大部分差異。在此之上，門牌級微區位（捷運、醫院、學區、生活機能）讓 XGBoost 測試集 MAPE 從 12.97% 降到 11.38%；但單一空間特徵的影響都很小，效果來自多個特徵的累積。
2. **合理租金可估到約 ±11% 的誤差。** 最終模型 2026Q3 測試集 MAPE 11.38%、R² 0.891，80% 合理區間的實際覆蓋率 81.0%。適合用來判斷「開價落在行情的哪個位置」，不適合當成精確定價。
3. **偏離行情的物件，多數有可解釋的原因。** 明顯偏貴 697 筆、明顯划算 2,558 筆；偏貴常伴隨面積登錄問題或租金含其他費用，划算集中在社宅。偏離同路段行情 ±50% 以上的案件中，85.5% 用坪數、屋齡、社宅等條件就能解釋，所以只拿「同地段行情」比較很容易誤判。
4. **行政區不是租屋市場的好邊界。** 行政區分群可得到 3 種穩定的市場類型；但控制物件條件後，雙北呈現由內而外 6 個租屋次市場，30 區中有 13 區被切成兩個以上，同一區內的區位溢價最多可差 49 個百分點（士林）。
5. **每坪租金上漲，大部分來自市場往小坪數套房移動。** 全部型態合計，臺北市每坪漲 22.1%；只看整戶出租只漲 3.4%。
6. **資料多不一定比較好。** 總經與行政區人口月資料粒度太粗（薪資在 3 年間只有 6 個獨立數值），放進樹模型反而過擬合；時序方法能縮小低估偏差，但整體誤差變大。最後保留的是能細到每個門牌的空間特徵。

## 限制

**資料**
- **樣本不代表整個租屋市場。** 實價登錄的租賃案件主要來自包租代管業者與仲介申報，房東自租、私下成交大多不在資料中。資料中 68.6% 是社宅包租代管（新北 77.3%、臺北 51.2%），對一般市場物件的代表性有限。
- **成交租金不等於開價。** app 拿使用者輸入的開價和成交行情比較，兩者本來就可能有議價落差，「偏貴」的判斷要把這點考慮進去。
- **登錄品質。** 面積登錄錯誤、租金是否含管理費或車位等費用，無法從資料完全辨識；約 0.9% 的案件只能定位到行政區中心。
- **外部圖資。** 醫院、額滿學校名單為人工整理，額滿名單會逐年變動；OpenStreetMap 生活機能點位的完整度因地區而異。

**模型**
- **只用一季做最終測試。** 2026Q3 測試集之外，只有 4 個季度的滾動驗證；最終模型在測試集仍有約 −1.9% 的系統性低估，租金上漲趨勢沒有完全被模型外推。
- **執行環境會影響數字。** 同一個 Model B 在 Windows 與 macOS 的測試集 MAPE 差 0.09 pp，跨環境比較時差距在 0.1 pp 左右的結果不宜過度解讀。
- **SHAP 是相關，不是因果。** 社宅每坪低約 24%、醫院甜甜圈效應等，都只能解讀為「控制其他條件後的關聯」。
- **偏遠地區較不可靠。** 成交不足 30 筆的行政區合併成「其他偏遠區」，這些地方的預測與區間參考價值較低。

**異常偵測與分群**
- **異常沒有標準答案。** 資料沒有「真的異常」的標籤，robust z 門檻 3.0 與 Isolation Forest 的結果只能靠規則標籤與人工抽查解讀，無法計算準確率。
- **分群樣本少、界線是近似。** 行政區分群只有 32 個行政區當樣本；次市場的界線會隨網格大小移動（ARI 0.45–0.61），且只涵蓋成交足夠的地方。

---

## 重現步驟

需要 Python 3.12 以上（已在 Windows／Python 3.12 與 macOS／Python 3.13 執行過）。在專案根目錄依序執行（macOS 先看下方「macOS 注意事項」）：

```bash
pip install -r requirements.txt

# 1. 基礎資料清理、EDA、基準模型、異常偵測與行政區分群
python src/download_data.py        # 下載實價登錄租賃資料與行政區界線到 data/raw/
python src/preprocess.py           # 清理 → data/processed/rentals_clean.csv
python src/eda.py                  # 探索性分析圖表
python src/model.py                # Baseline 模型、合理區間、SHAP → models/xgb_rent.joblib
python src/anomaly.py              # 異常偵測
python src/cluster.py              # 行政區分群與地圖

# 2. 空間特徵工程、最終 Model B 訓練與延伸實驗
python src/spatial_features.py     # 計算 31 項空間 POI 與領域交互特徵 → rentals_features.csv
python src/train_model_b.py        # 訓練 Model B 與路段座標表 → models/xgb_rent_model_b.joblib、road_coords.csv
python src/model_spatial.py        # Baseline vs. Model B vs. Stage-4 KNN 比較與空間泛化檢核
python src/plot_quarterly_scatter.py  # 季度每坪／總月租散佈圖（eda_09、eda_10）
python src/model_spatiotemporal.py # 五步驟時空模型與消融實驗
python src/model_multimodal.py     # 人口遷徙與總經多模態實驗

# 3. 生活機能（OpenStreetMap）特徵與 app 使用的最終模型
python src/life_features.py        # 下載並清理 OSM 點位、計算 17 項生活機能特徵 → rentals_life_features.csv
python src/model_life.py           # Model B vs. B＋生活機能比較實驗 → reports/model_life_results.txt
python src/train_model_life.py     # 訓練 app 模型 → models/xgb_rent_model_life.joblib、road_life_stats.csv
python src/cluster_submarket.py    # 區位溢價與空間相連租屋次市場 → reports/cluster_submarket_results.txt

# 4. 啟動租金合理性檢查工具（使用 Model B ＋ 生活機能）
python -m streamlit run app.py
```

repo 已附上處理後資料（`data/processed/`）與訓練好的模型（app 使用的 `models/xgb_rent_model_life.joblib`、`models/xgb_rent_model_b.joblib` 及原始基準 `models/xgb_rent.joblib`），clone 後安裝套件即可直接執行 `python -m streamlit run app.py`。原始資料約 100 MB 未放進 repo，需要時用 `python src/download_data.py` 下載。

### macOS 注意事項

macOS 通常沒有 `python` 指令，建議建立虛擬環境後用環境裡的 Python 執行；XGBoost 另外需要 OpenMP：

```bash
brew install libomp
python3 -m venv .venv
source .venv/bin/activate        # 之後 python、pip 都會指向 .venv
pip install -r requirements.txt
python -m streamlit run app.py
```

- 若執行 `download_data.py` 出現 `CERTIFICATE_VERIFY_FAILED`，是 Python 找不到系統憑證：python.org 版 Python 可執行「應用程式／Python 3.x／Install Certificates.command」，或改用 `curl` 手動下載到 `data/raw/`。
- 圖表中文字型會依序使用 Microsoft JhengHei、PingFang TC、Heiti TC，macOS 內建字型即可正常顯示。
- 同一支程式在 macOS 與 Windows 的模型數字可能有些微差異（Model B 測試集 MAPE 相差約 0.09 pp），見「模型演進與實驗紀錄」的說明。

---

## 資料夾與主要檔案

- `app.py`：Streamlit 租金合理性檢查介面（互動地圖、微區位選擇、周邊機能與生活機能摘要、SHAP 解釋與相似成交）
- `src/`：各步驟程式
  - `rent_checker.py`：即時空間與生活機能特徵計算、定位與預測邏輯
  - `map_ui.py`：app 地圖元件（可收合圖層選單、畫面中心圖釘）
  - `life_features.py`、`model_life.py`、`train_model_life.py`：生活機能特徵、比較實驗與 app 模型訓練
  - `cluster.py`、`cluster_submarket.py`：行政區分群（含穩健性檢查）與控制物件條件後的租屋次市場
  - `spatial_features.py`、`train_model_b.py`、`model_spatial.py`、`model_spatiotemporal.py`、`model_multimodal.py`、`plot_quarterly_scatter.py`：空間特徵工程與五階段延伸實驗腳本
- `data/processed/`：清理後資料與外部圖資
  - `rentals_clean.csv`、`rentals_geocoded.csv`、`rentals_features.csv`、`rentals_features_multimodal.csv`、`road_coords.csv`、`rentals_life_features.csv`、`road_life_stats.csv`
  - `taipei_newtaipei_life_pois.csv`（OpenStreetMap 生活機能點位）
  - `district_clusters.csv`（行政區分群結果，app 的「市場類型」）、`submarket_cells.csv`（1 km 網格區位溢價與次市場）
  - `taipei_newtaipei_transit_stations.csv`、`taipei_newtaipei_hospitals.csv`、`taipei_newtaipei_schools.csv`
  - `taipei_newtaipei_population_migration.csv`、`taipei_newtaipei_macro_indicators.csv`、`taipei_newtaipei_pop_macro_integrated.csv`
- `models/`：`xgb_rent_model_life.joblib`（app 使用，Model B ＋ 生活機能）、`xgb_rent_model_b.joblib`（Model B）、`xgb_rent.joblib`（原始基準模型）
- `reports/figures/`：所有 EDA、空間特徵、時序、多模態實驗與分群（`cluster_*`、`submarket_*`）圖表
- `reports/*.txt`：各步驟與各實驗的完整數字摘要；`reports/anomaly_review_sample.csv` 為人工抽查樣本
- `change.md`：獨立版實驗紀錄與最終模型選型說明

---

## 資料來源

- [內政部不動產成交案件實際資訊資料供應系統](https://plvr.land.moi.gov.tw/DownloadOpenData)：雙北租賃實價登錄案件
- [鄉鎮市區界線（TWD97 經緯度）](https://data.gov.tw/dataset/7441)：內政部國土測繪中心
- 臺北市／新北市政府資料開放平台：官方門牌位置數值資料（TWD97）、軌道交通站點、各區額滿國中小名單、新北市物價統計月報
- 衛生福利部／健保署／教育部：醫學中心與教學醫院評鑑名錄、大專院校與高級中等學校名錄
- 內政部戶政司／臺北市政府民政局：各行政區月度人口與遷徙統計
- 中央銀行／行政院主計總處：五大銀行新承做房貸利率、各縣市薪資與房租指數統計

- [OpenStreetMap](https://www.openstreetmap.org/)（Overpass API）：生活機能點位與 app 地圖底圖

政府資料皆採政府資料開放授權條款－第 1 版；OpenStreetMap 資料採 ODbL 授權（© OpenStreetMap contributors）。
