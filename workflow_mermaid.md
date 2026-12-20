# 專案流程圖（Mermaid 原始碼）

簡報「workflow版」第 2、4、7 頁的圖。改完可貼到 https://mermaid.live 重新匯出圖片。

## 整個專題的流程（第 2 頁）

```mermaid
flowchart TB
  subgraph P[" "]
    direction LR
    L1["<b>準備資料</b>"] ~~~ Q["<b>1 定義問題</b><br/>四個研究問題"] --> D["<b>2 收集資料</b><br/>實價登錄 159,315 筆"] --> C["<b>3 清理資料</b><br/>剩 114,907 筆"] --> E["<b>4 探索分析</b><br/>畫圖找規律"]
  end
  subgraph B[" "]
    direction LR
    L2["<b>建立模型</b>"] ~~~ M["<b>5 基準模型</b><br/>35 個特徵，誤差 13.0%"] --> X["<b>加入位置特徵</b><br/>交通、醫療、學區、生活機能"] --> F["<b>5 最終模型</b><br/>83 個特徵，誤差 11.4%"]
  end
  subgraph U[" "]
    direction LR
    L3["<b>挖掘應用</b>"] ~~~ H["<b>6 影響因素</b><br/>SHAP 解釋基準模型"] ~~~ A["<b>6 異常偵測</b><br/>看基準模型的誤差"] ~~~ K["<b>6 行政區分群</b><br/>K-means 分清理後資料"] ~~~ W["<b>7 租金健檢網站</b><br/>用最終模型估價"]
  end
  P --> B --> U
  class Q,D data
  class C,E,X,H,A,K work
  class M,F model
  class W out
  class L1,L2,L3 label
  classDef label fill:#FFFFFF,stroke:#FFFFFF,color:#465A6C
  classDef data fill:#EFF3F5,stroke:#B4BDC3,color:#10243A
  classDef work fill:#FFFFFF,stroke:#10243A,color:#10243A
  classDef model fill:#1F7A8C,stroke:#1F7A8C,color:#FFFFFF
  classDef out fill:#10243A,stroke:#10243A,color:#FFFFFF
  style P fill:#FFFFFF,stroke:#B4BDC3
  style B fill:#FFFFFF,stroke:#B4BDC3
  style U fill:#FFFFFF,stroke:#B4BDC3
```

## 83 個特徵從哪裡來（第 4 頁）

```mermaid
flowchart LR
  R["<b>清理後的租約</b><br/>114,907 筆"] --> B["<b>原始欄位：35 個</b><br/>坪數、屋齡、行政區等"]
  R --> G["<b>門牌轉成座標</b><br/>98.5% 精確到門牌"]
  T["<b>公共設施</b><br/>軌道車站 197 站<br/>教學醫院 41 個院區<br/>學校 140 筆"] --> P["<b>交通、醫療、學區：31 個</b><br/>距離、範圍、條件組合"]
  O["<b>OpenStreetMap</b><br/>店家等 32,892 個點"] --> L["<b>生活機能：17 個</b><br/>數量、距離、綜合分數"]
  G --> P
  G --> L
  B --> F["<b>模型輸入</b><br/>共 83 個特徵"]
  P --> F
  L --> F
  class R,T,O data
  class G,B,P,L work
  class F model
  classDef data fill:#EFF3F5,stroke:#B4BDC3,color:#10243A
  classDef work fill:#FFFFFF,stroke:#10243A,color:#10243A
  classDef model fill:#1F7A8C,stroke:#1F7A8C,color:#FFFFFF
  classDef out fill:#10243A,stroke:#10243A,color:#FFFFFF
```

## 模型訓練流程（第 7 頁）

```mermaid
flowchart LR
  A["<b>可用資料</b><br/>113,756 筆"] --> T["<b>訓練集</b><br/>107,623 筆<br/>2026Q2 以前"]
  A --> E["<b>測試集</b><br/>6,133 筆<br/>2026Q3"]
  T --> V["<b>第 1 次訓練</b><br/>5 折交叉驗證<br/>算出合理區間"]
  T --> M["<b>第 2 次訓練</b><br/>用整個訓練集<br/>得到測試用模型"]
  V --> X["<b>測試集評估</b><br/>誤差 11.4%<br/>區間涵蓋 81.0%"]
  M --> X
  E --> X
  X --> F["<b>第 3 次訓練</b><br/>用全部可用資料<br/>最終模型給網站用"]
  class A,T,E data
  class V,M,X work
  class F model
  classDef data fill:#EFF3F5,stroke:#B4BDC3,color:#10243A
  classDef work fill:#FFFFFF,stroke:#10243A,color:#10243A
  classDef model fill:#1F7A8C,stroke:#1F7A8C,color:#FFFFFF
  classDef out fill:#10243A,stroke:#10243A,color:#FFFFFF
```

## 網站估價的判斷流程

圖片：`reports/figures/workflow_site.png`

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

## 整個專題的系統架構

黃色是資料來源，紫色是事先做好的分析，綠色是網站功能，灰色虛線是沒有放上網站的部分。

圖片：`reports/figures/workflow_architecture.png`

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
