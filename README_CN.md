# TL-Adjusted Lasso：目标域处理效应估计

[English](README.md) · [核验报告](docs/audit.md)

本项目源于 2026 年北京师范大学统计学本科毕业论文。它研究一个与 A/B 测试相通的问题：目标实验样本较少、处理前协变量维度较高时，能否利用其他实验或总体的数据提高处理效应估计精度？随机分配支持组内因果识别，跨域借用还需要考虑不同总体的结果模型能否共享信息。

Adjusted Lasso 用加权平方损失拟合线性结果模型，只对协变量系数施加 $\ell_1$ 惩罚。模拟中先分别拟合各域，并用一维高斯核估计残差密度。源域观测按目标与本域的残差密度之比加权，密度比截断在 $[0.05,20]$。源域层得分将平均截断密度比与目标域预测风险的指数衰减项相乘，归一化后再乘域内相对样本权重。惩罚参数与温度参数由目标域预测交叉验证选择。完整公式见英文版。

![三类异质性下的历史处理效应 MSE](figures/simulation-mse.png)

历史表显示，最低异质性下直接合并在九组设定中均优于 TLAL。参数偏移和混合偏移各有 15/18 个设定中 TLAL 优于直接合并。仅协变量均值改变时，直接合并在 18/18 个设定中优于 TLAL。较强偏移下仍可能发生负迁移。例如只有一个低偏移源域且参数偏移强度为 1.2 时，TLAL 的 MSE 为 0.0952，目标域单独估计为 0.0636，Oracle 为 0.0844。

NHEFS 的目标域是 50 岁及以上的参与者。归档点估计分别为 2.866、3.347 和 3.172 kg，200 次 Bootstrap 的标准误分别为 0.716、0.457 和 0.445，对应目标域单独估计、直接合并和样本加权。本次完整回放复现了 600 个逐方法、逐抽样估计，与归档的最大绝对差异为 2.4e-13 kg。实证实现对全体源样本密度比做全局归一化，源域风险用于诊断。区间收窄反映这一流程下的抽样变异，无法检验未测量混杂或迁移偏差。因果解释依赖一致性、条件可交换性、正值性及目标域结果模型的适切性。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m experiments.simulate --out runs/simulation-quick
python -m experiments.simulate --full --out runs/simulation-full
python -m applications.nhefs --download --data data/nhefs_complete.csv --out runs/nhefs-quick
python -m applications.nhefs --full --data data/nhefs_complete.csv --out runs/nhefs-full
```

模拟全量包含 54 个设置，每组 200 次。实证快速运行使用 5 次 Bootstrap。数据出处、复现边界和结果文件说明见[核验报告](docs/audit.md)。
