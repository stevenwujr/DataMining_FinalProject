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
