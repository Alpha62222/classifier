# 代码中缺失的美国公司限制条件分析

## 当前状态
代码**没有**限定为美国公司，可能包含：

### 1. 非美国注册公司
- 🇨🇦 加拿大公司（用USD报告）
- 🌍 其他国家的ADR（美国存托凭证）
- 示例：Royal Dutch Shell, Toyota 等在美上市的外国公司

### 2. 非普通股
- 优先股 (shrcd = 12, 14, ...)
- 其他证券类型
- 封闭式基金等

---

## 建议添加的过滤条件

### 选项 A：限制为美国注册公司（Compustat）
```python
sql_company = """
select gvkey, addzip, state, incorp, fyrc
from comp.company
where incorp = 'USA'  -- 添加此条件
"""
```

### 选项 B：限制为美国交易的普通股（CRSP）
```python
# 1. 修改开关
USE_LOCAL_SHRCD = True

# 2. 添加过滤逻辑（在 SHRCD 匹配后）
if USE_LOCAL_SHRCD:
    # ... 现有代码 ...
    compdata = compdata.merge(tmp3, on=['gvkey','fyear'], how='left')

    # ✅ 添加这行：
    compdata = compdata[compdata['shrcd'].isin([10, 11])].copy()
    print("[OK] 已过滤 SHRCD=10/11 (美国普通股)")
```

**SHRCD 含义**：
- `10` = 美国公司普通股（NYSE/AMEX/NASDAQ）
- `11` = 美国公司普通股（其他交易所）
- `12+` = 其他类型（优先股、ADR等）

### 选项 C：双重限制（最严格）
同时使用 `incorp='USA'` **和** `shrcd in (10,11)`

---

## 推荐方案

根据研究惯例，建议：

1. **最低要求**：添加 SHRCD 过滤（排除非普通股）
2. **标准做法**：SHRCD + 注册地过滤（排除外国公司）
3. **额外清洗**：可考虑排除金融行业 (SIC 6000-6999) 和公用事业 (SIC 4900-4999)

```python
# 示例：完整的美国公司过滤
compdata = compdata[
    (compdata['shrcd'].isin([10, 11])) &      # 普通股
    (compdata['incorp'] == 'USA') &           # 美国注册
    (~compdata['sic_num'].between(6000, 6999)) &  # 排除金融
    (~compdata['sic_num'].between(4900, 4999))    # 排除公用事业
].copy()
```

---

## 当前代码影响

如果不添加这些过滤：
- ❌ 可能包含数百家非美国公司
- ❌ 样本统计特征会被扭曲
- ❌ 与主流金融研究不可比（多数论文都限定美国公司）
