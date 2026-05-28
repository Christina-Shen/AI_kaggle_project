---
title: Novozymes Enzyme Stability Prediction
tags: [Kaggle_expert]

---

# Novozymes Enzyme Stability Prediction — Pipeline Workflow
將酵素蛋白質突變資料（序列 + 3D 結構）轉換為熱穩定性（Tm）預測值，採用「**分類轉回歸**」的策略：先將連續目標離散化成類別，用集成分類器訓練，再以機率加權平均還原為連續預測值。
link: https://www.kaggle.com/code/christina0626/prediction-1?scriptVersionId=130842281


---

## 整體架構

```
原始資料 (CSV + PDB)
    │
    ▼
特徵工程（序列 + 結構）
    │
    ▼
目標離散化（連續 → N 個 Bin 類別）
    │
    ▼
第一階段分類模型（5-Fold CV）
    │
    ├── OOF 機率 → 還原連續預測（train meta-feature）
    └── 全量訓練 → 預測 test meta-feature
    │
    ▼
第二階段分類模型（精選特徵 + meta-feature）
    │
    ▼
最終預測 + submission.csv
```

---



## 1. PDB Feature engineering:

### What is pdb file atom: 
某個蛋白質結構的 3D 座標資料 把這張 3D 地圖轉成表格

Protein sequence
    ↓
透過實驗測定 / 結構預測 / relaxed model
    ↓
得到 PDB structure file
    ↓
PDB file 裡面記錄每個 atom 的 3D 座標
![image](https://hackmd.io/_uploads/HyqjEZC6Wg.png)
| record_name | atom_number | atom_name | residue_name | chain_id | residue_number | x_coord | y_coord | z_coord |
| ----------- | ----------: | --------- | ------------ | -------- | -------------: | ------: | ------: | ------: |
| ATOM        |           1 | N         | MET          | A        |              1 |  11.104 |  13.207 |  12.456 |
| ATOM        |           2 | CA        | MET          | A        |              1 |  12.560 |  13.401 |  12.789 |
| ATOM        |           3 | C         | MET          | A        |              1 |  13.100 |  12.050 |  13.200 |
| ATOM        |           4 | O         | MET          | A        |              1 |  12.600 |  11.000 |  13.300 |


這部分的目的是計算突變位置在 3D 空間中的變化或其相對位移。
row 則是： 這次突變發生在哪一顆蛋白質、哪一個位置
### 步驟與運算：


1.  **定義主鏈原子 (Main-chain Atoms)**:
    * 選擇蛋白質結構中標準的四個原子：`N` (氮), `H` (氫), `CA` (Alpha 碳), `O` (氧)。
    * 這四個原子構成氨基酸殘基的主幹。

2.  **計算原始質心 (Centroid 1)**:
    * 從 `atom_df` 中篩選出屬於該殘基的上述四種原子。
    * 計算這些原子在 $x, y, z$ 三個維度上的平均值，得到一個座標向量 $\vec{C_1}$。

3.  **計算目標質心 (Centroid 2)**:
    * 從臨時變數 `tmp`（通常代表突變後或特定殘基的原子集）中篩選相同的四種原子。
    * 同樣計算平均座標，得到向量 $\vec{C_2}$。

4.  **計算距離平方 (Squared Distance)**:
    * 計算位移向量 $\vec{dist} = \vec{C_2} - \vec{C_1}$。
    * **新特徵 `location3d`**: 透過點積 (Dot Product) 計算 $\vec{dist} \cdot \vec{dist}$，這等同於兩質心間距離的平方 ($d^2$)。


row.position
    ↓
找到 PDB 中對應 residue
    ↓
使用 backbone atoms N, H, CA, O 計算每個 residue 的 3D centroid
    ↓
計算所有 residue 到突變點的 3D 距離
    ↓
選出最近的 k 個 residues
    ↓
對每個 neighbor residue 計算：
    - normalized distance
    - 3D direction angles
    - projected direction angles
    ↓
加入突變序列資訊：
    - WT
    - MUT
    - position
    - relative_position
    ↓
加入突變點相對於整體蛋白中心的位置：
    - location3d
    ↓
加入 target 與 metadata：
    - ddG
    - dTm
    - pdb
    - source
    - pH
    
    

---

## 2. ProteinAanlysis feature engineering:
這段使用 Bio.SeqUtils.ProtParam.ProteinAnalysis 從蛋白質胺基酸序列中萃取整體的生化特徵，用來描述該 protein sequence 的物理化學性質。
```python

X = ProteinAnalysis(sequence)
```
| Feature                  | 意義                                  |
| ------------------------ | ----------------------------------- |
| `molecular_weight`       | 蛋白質分子量                              |
| `aromaticity`            | 芳香族胺基酸比例，例如 F, W, Y                 |
| `instability_index`      | 蛋白質穩定性指標，數值越高通常代表越不穩定               |
| `flexibility`            | 序列局部柔軟度，用來描述 protein backbone 的彈性傾向 |
| `gravy`                  | 親水/疏水性平均值，越高代表越疏水                   |
| `isoelectric_point`      | 等電點 pI，蛋白質淨電荷為 0 時的 pH              |
| `sec_str_helix_fraction` | 預測可能形成 α-helix 的比例                  |
| `sec_str_turn_fraction`  | 預測可能形成 turn 的比例                     |
| `sec_str_sheet_fraction` | 預測可能形成 β-sheet 的比例                  |

## Target transformation

train_y = np.log1p((-1) * train_x["ddG"].astype("float32"))

## 3. 訓練: 
你建立了四個不同類型的 regression model：

elastic_net = ElasticNet()
lightgbm = LGBMRegressor()
xgboost = XGBRegressor()
catboost = CatBoostRegressor(silent=True)


# 模型訓練 Workflow

## 概覽

本專案針對酵素穩定性預測（Novozymes Enzyme Stability Prediction）任務，採用多階段集成學習策略。

---

## Phase 1：訓練集模型訓練（VotingRegressor）

### 使用模型
| 模型 | 說明 |
|------|------|
| ElasticNet | 線性正則化模型（L1 + L2） |
| LightGBM | 梯度提升決策樹（輕量化） |
| XGBoost | 梯度提升決策樹（高效能） |
| CatBoost | 梯度提升決策樹（類別特徵友好） |

### 流程

```
train_x, train_y
      │
      ▼
VotingRegressor（ElasticNet + LightGBM + XGBoost + CatBoost）
      │
      ▼
KFold 交叉驗證（n_splits=5, shuffle=True, random_state=42）
      │
      ▼
cross_val_predict → predictions
      │
      ▼
評估：Mean Squared Error（MSE）
```

---

## Phase 2：特徵重要性分析

各模型分別在完整訓練集上 fit，取得特徵重要性：

| 模型 | 重要性來源 |
|------|------------|
| ElasticNet | `np.abs(coef_)` |
| LightGBM | `feature_importances_` |
| XGBoost | `feature_importances_` |
| CatBoost | `feature_importances_` |

- 計算四模型**平均特徵重要性**
- 繪製長條圖（Bar Chart）視覺化

---

## Phase 3：特徵擴充

```
train_x  +  df（額外特徵）
      │
      ▼
train_x_n = pd.concat([train_x, df], axis=1)
```

---

## Phase 4：深度學習模型（Neural Network）

使用 TensorFlow / Keras 建立 MLP 回歸模型：

```
Input（train_x_n 欄位數）
      │
      ▼
Dense(64, activation='relu')
      │
      ▼
Dense(1, activation='linear')
      │
      ▼
Compile：loss='mse', optimizer='adam'
      │
      ▼
Fit：epochs=10, batch_size=32
```

---

## Phase 5：測試集融合預測（Stacking / Blending）

### 資料來源
| 欄位 | 來源 |
|------|------|
| `our_predicted_data` | 自訓練模型預測結果 |
| `public_lb_data_1` | Public LB 0.865 提交結果 |
| `public_lb_data_2` | Public LB 0.878 提交結果 |

以上三個預測結果合併為 `merged_data`，作為 meta-features。

---

## Phase 6：Meta 模型訓練（第二層 VotingRegressor）

### 使用模型
| 模型 | 說明 |
|------|------|
| DecisionTreeRegressor | 決策樹 |
| SVR | 支援向量回歸 |
| RandomForestRegressor | 隨機森林 |
| GradientBoostingRegressor | 梯度提升 |

### 流程

```
merged_data（meta-features）, test_y（真實標籤）
      │
      ▼
VotingRegressor（Tree + SVR + RF + GB）
      │
      ▼
各模型預測值 → 計算 model_weights（各模型平均預測比例）
      │
      ▼
視覺化：Pie Chart（模型權重）
      │
      ▼
y_pred = voting_regressor.predict(merged_data)
```

---

## Phase 7：加權特徵重要性分析（Meta 模型）

- 取 DecisionTree、RandomForest、GradientBoosting 的 `feature_importances_`
- 乘以對應的 model weight，加總得到最終加權特徵重要性
- 繪製 Pie Chart 視覺化

---

## Phase 8：評估與輸出

```
y_pred vs test_y
      │
      ▼
MSE 評估

      │
      ▼
輸出 submission.csv
欄位：seq_id, tm
```

---

## 整體流程總結

```
Raw Data
   │
   ├─ Phase 1：VotingRegressor（4模型）+ KFold CV → MSE 評估
   │
   ├─ Phase 2：各模型特徵重要性分析
   │
   ├─ Phase 3：特徵擴充（train_x_n）
   │
   ├─ Phase 4：MLP 神經網路訓練
   │
   ├─ Phase 5：整合外部預測結果 → merged_data
   │
   ├─ Phase 6：Meta VotingRegressor（4模型）訓練
   │
   ├─ Phase 7：加權特徵重要性分析
   │
   └─ Phase 8：MSE 評估 → submission.csv
```
