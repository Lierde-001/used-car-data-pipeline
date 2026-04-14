# 📖 二手车价格预测系统 - 数据字典与特征工程指南

本数据字典定义了经过清洗流水线（Data Pipeline）处理后的最终特征宽表结构。该表共包含 35+ 维特征，可直接用于下游 XGBoost / PyTorch 等机器学习模型的训练。

## 📊 一、 核心特征字段详表

### 1. 车辆基本信息 (Vehicle Basic Info)
| 字段名 | 类型 | 描述 | 预处理状态 |
| :--- | :--- | :--- | :--- |
| `vehicle_id` | String | 车辆全局唯一标识符 | ✅ 去重校验完毕 |
| `brand` | Categorical | 车辆品牌 (128个主流品牌) | ✅ 统一名称映射 |
| `model` | Categorical | 车辆具体款型 (15,800款) | ✅ 标准化处理 |
| `production_year` | Int | 车辆出厂年份 | ✅ 异常值剔除 |
| `displacement` | Float | 发动机排量 (L) | ✅ 缺失值中位数填充 |
| `transmission` | Categorical | 变速箱类型 | ✅ 统一映射 (手动/自动/手自一体) |
| `fuel_type` | Categorical | 燃油类型 (汽油/柴油/纯电/混动) | ✅ 类别清洗 |

### 2. 使用状况特征 (Usage Condition)
| 字段名 | 类型 | 描述 | 预处理状态 |
| :--- | :--- | :--- | :--- |
| `mileage` | Float | 表显行驶里程 (万公里) | ✅ 3σ原则剔除极端值 |
| `usage_duration` | Float | 实际上路使用时长 (月) | ✅ 基于上牌时间计算 |
| `accident_history` | Boolean | 是否有重大事故记录 | ✅ 缺失值标记为未知 |
| `number_of_owners` | Int | 历史过户次数 | ✅ 异常高频过户降权处理 |

### 3. 地域与市场特征 (Geo & Market)
| 字段名 | 类型 | 描述 | 预处理状态 |
| :--- | :--- | :--- | :--- |
| `city` | Categorical | 车辆所在城市 (35个重点城市) | ✅ 城市名称统一化 |
| `city_tier` | Categorical | 城市线级 (一线/新一线/二线等) | ✅ 基于城市名动态衍生 |
| `listing_date` | Date | 车辆首次上架日期 | ✅ 时间格式转换 |
| `is_holiday` | Boolean | 上架日是否为法定节假日 | ✅ 节假日日历关联匹配 |

### 4. 价格与热度特征 (Price & Popularity) - **Target Variables**
| 字段名 | 类型 | 描述 | 预处理状态 |
| :--- | :--- | :--- | :--- |
| `listing_price` | Float | 卖家初始挂牌价 (万元) | ✅ 单位统一 |
| `final_price` | Float | **[预测目标]** 最终成交价 (万元) | ✅ 剔除极值，生成 `log(price)` 平滑 |
| `view_count` | Int | 详情页累计浏览次数 | ✅ 归一化处理 |
| `days_on_market` | Int | 上架到成交耗时 (天) | ✅ 异常负数时间修复 |

---

## 🛠️ 二、 特征工程 (Feature Engineering) 建议指南

针对交接给算法组的数据，提供以下特征编码与分箱建议：

### 1. 连续数值特征分桶 (Bucketing)
针对非线性特征，建议进行分箱操作以提升模型鲁棒性：
* **`mileage` (里程)**: `[0, 5, 10, 15, 20, inf]` (万公里)
* **`production_year` (年份)**: `[1990, 2000, 2010, 2015, 2020, 2024]`
* **`displacement` (排量)**: `[0, 1.6, 2.0, 2.5, 3.0, 5.0, inf]` (L)

### 2. 类别特征编码策略 (Encoding)
* **高基数特征 (High Cardinality)**:
    * `brand` (128个): 推荐使用 **Target Encoding**（目标编码）
    * `model` (15,800个): 推荐使用 **Frequency Encoding**（频数编码）
* **低/中基数特征 (Low Cardinality)**:
    * `transmission`, `fuel_type`: 推荐使用 **One-Hot Encoding**（独热编码）

### 3. 强相关衍生特征建议 (Feature Interaction)
* **使用强度指数**: `mileage / max(1, 车龄)`
* **品牌区域溢价系数**: `city_mean_price / national_mean_price`
* **市场流通热度**: `view_count / days_on_market`