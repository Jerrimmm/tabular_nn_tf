
# TensorFlow Tabular – Group Quantile + Your SoftBin/Quantile Integrated

- 保留你的 `QuantileTransform` / `SoftBinTransform` 源码；新增 `GroupQuantileTransform`（按组路由）。
- `build_model(cfg, quantile_fit_data=...)` 内置**按组拟合 quantiles/references**（使用 `sklearn.preprocessing.QuantileTransformer`）。

## 配置要点
- `FeatureConfig.quantile_group_key = "country"` 开启**分组 Quantile**；
- 可选 `FeatureConfig.quantile_fit_params` 传给 sklearn（或在 `quantile_fit_data["params"]` 覆盖）；
- 也可直接把你离线算好的 `quantile_boundaries_group / quantile_references_group` 写入配置，跳过拟合。

## 数据传入
```python
quantile_fit_data = {
  "numerical_features": X_num_np,  # [N, D], 列顺序与 num_features 对齐
  "group_values": group_np,        # [N], 与 quantile_group_key 对齐的组名
  "params": {"n_quantiles": 100}   # 可选
}
model = build_model(cfg, quantile_fit_data=quantile_fit_data)
```
