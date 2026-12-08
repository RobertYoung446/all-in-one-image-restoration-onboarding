# PyTorch Basics Notes

## Day 3：10 行训练流程

1. 固定随机种子，使教学实验尽量可以重复。
2. 准备输入 `x` 与目标 `target`，并确认二者的 shape、dtype 和 device。
3. 创建继承自 `nn.Module` 的模型，并把模型移动到与数据相同的 device。
4. 创建损失函数，用一个标量衡量预测与目标之间的差距。
5. 创建优化器，并把 `model.parameters()` 交给它管理。
6. 调用 `model.train()`，让模型进入训练模式。
7. 每轮先调用 `optimizer.zero_grad()`，清除上一轮累积的梯度。
8. 执行 `prediction = model(x)` 和 `loss = loss_fn(prediction, target)`。
9. 调用 `loss.backward()` 计算梯度，再调用 `optimizer.step()` 更新参数。
10. 验证时调用 `model.eval()` 和 `torch.no_grad()`，计算指标但不更新参数。

## Day 2–3：必须会解释的 12 个问题

- [ ] 1. `shape`、`dtype`、`device` 分别描述 Tensor 的什么属性？
- [ ] 2. `reshape` 与 `permute` 的区别是什么，HWC 转 CHW 应该用哪个？
- [ ] 3. `requires_grad=True` 会让 PyTorch 做什么？梯度通常保存在哪里？
- [ ] 4. 为什么连续调用 `backward()` 前通常需要清零梯度？
- [ ] 5. 自定义模型为什么要继承 `nn.Module` 并调用 `super().__init__()`？
- [ ] 6. `__init__()` 与 `forward()` 各自负责什么？
- [ ] 7. `nn.Linear` 和 `nn.Conv2d` 分别适合什么形状的数据？
- [ ] 8. 为什么两层 MLP 的 Linear 层之间通常需要 ReLU 等非线性激活？
- [ ] 9. `model.parameters()` 返回什么，优化器为什么需要这些对象？
- [ ] 10. `zero_grad → forward → loss → backward → step` 每一步分别做什么？
- [ ] 11. `model.train()` 与 `model.eval()` 的区别是什么？
- [ ] 12. 为什么验证时通常同时使用 `model.eval()` 和 `torch.no_grad()`？

## 最小验收标准

- 能从头写出五步核心训练顺序。
- 能指出输入、预测与目标的 shape。
- 能查看至少一个参数的 shape 与梯度。
- 能解释 loss 下降意味着什么，以及为什么它不保证每一步都严格下降。
- 能说清楚 `eval()` 与 `no_grad()` 不能相互替代的原因。
