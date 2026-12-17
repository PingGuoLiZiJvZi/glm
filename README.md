# GLM-5.3-Flash W8A8

在 Ascend 910B4-1 上运行文本模型的常驻 Mega-Kernel。模型目录为 `./GLM-5.3-Flash-w8a8`，脚本使用本机 Docker 镜像 `qwen38-ascend:verified`。

## 构建与测试

```bash
./cpu.sh bash cpu/build.sh
./cpu.sh bash cpu/build_recurrent.sh
./cpu.sh bash cpu/build_attention.sh
./cpu.sh bash cpu/build_ordered_pool.sh
./build.sh
./cpu.sh python3 -m unittest discover -s tests
./cpu.sh python3 -m glm_mega.budget
```

构建和 CPU 测试不占用 NPU。`./dev.sh` 默认使用物理卡 8，`--probe9` 使用卡 9，`--four` 使用卡 8–11。`GLM_RUNS` 指定快照和结果目录，容器内挂载为 `/runs`。

[部署方案](部署方案.md) · [独立参考与设备验证](glm_mega/验证.md) · [验收与性能指标](验收与性能指标.md) · [实测汇总](实测汇总.md)
