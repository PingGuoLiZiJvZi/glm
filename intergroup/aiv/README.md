# 映射 Host 的 AIV 单向搬运

## 成本模型

按 [GLM 流水线边界](../../README.md) 的四路均分估计。单路单行逻辑载荷 10,260 B，对齐到 10,272 B。4096 行紧凑打包为 42,024,960 B。910B4-1 每卡 40 个 AIV，每核 UB 192 KiB，按 [本机硬件参数](../../../qwen4/MegaKernel性能模型.md) 取 HBM 800 GB/s 作为理论上限。

单次提交搬运 S 字节，读写各 S 字节，其中本地 HBM 和映射 Host 各 S 字节，零浮点运算。一次完整中转的两次提交合计经过 PCIe 的有效载荷为 2S。每核分到一段连续区域，够每核一页时按 4 KiB 分，否则按 32 B 分，尾部只搬实际长度。每核两个 64 KiB 缓冲占用 128 KiB UB。若每核有 n 块，则 MTE2 和 MTE3 各执行 n 次，读完事件 n 对，复用事件 max(n−2,0) 对，末尾排空一次，无核间同步。

单行用 40 核时每核搬 256 或 288 B，只有一块，主要看提交和链路延迟。4096 行用 40 核时，20 核各 256 页、20 核各 257 页，总计 660 块。设整块读写分别耗时 r、w，单缓冲串行约 n(r+w)，双缓冲约 r+w+(n−1)max(r,w) 加事件开销。按每路假设 32 GB/s 的 Host 有效带宽，单向传输下界 1313.28 µs，HBM 下界 52.53 µs，16 块重叠最多节省约 49 µs 的 HBM 时间。Host 带宽、事件开销和直接映射读写能力均需实测。此实现用于与 ACL DMA 对照，不能据此预测优于 DMA。

## 调用约定

```cpp
extern "C" int relay_copy(void *stream, void *dst, const void *src, uint64_t bytes, uint32_t cores);
```

每次只做一段 D2H 或 H2D。调用方提供当前设备的本地 HBM 地址和该设备下映射 Host 的设备地址，两端不重叠，均按 32 B 对齐，长度为 32 B 的整数倍，0 表示空操作。cores 是实际 AIV 数，范围 1 到 40。接口不注册内存、不检查映射归属、不启用设备间直连。调用方需保证映射的生命周期、方向和可访问性。

返回值只反映参数检查和异步提交。调用方须核对流完成状态，并确认 D2H 完成且写入可见后才从另一设备的对应映射发起 H2D，待 H2D 完成后才复用缓冲。需用不同内容重复验证两端数据和缓存可见性。仅构建成功无法证明硬件支持映射 Host 读写。

## 无卡构建

在本目录执行，产物为 `build/librelay_aiv.so`。

```bash
sudo -n docker run --rm --network none --ipc private --user "$(id -u):$(id -g)" \
  -v "$PWD:/work" -w /work -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
  qwen4-ascend:baseline bash -ec '
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build -j4
    nm -D --defined-only build/librelay_aiv.so | grep " relay_copy$"'
```

## 跨组设备队列的成本估计

两对卡，接收端本地 NUMA 上的共享主机缓冲，2 MiB 分块，CPU 事件交接实测单向 23.56 GB/s。传送 160.31 MiB 约 7.78 ms，按 23.56 GB/s 流水估计约 7.14 ms。完整收发与最后确认仍占约 0.64 ms。小包双向 CPU 启动和同步一轮约 0.18 ms。检验把每块的事件交接改为每核各自检查进度能否缩短传输，特别是小包，同时验证不经 CPU 分块调度的可行性。

单核独立四槽，每槽 32 KiB，每卡 40 AIV，每对每向主机数据区 5 MiB。单核 UB 中各 32 KiB 收发及 32 B 标志。单向每 32 KiB 增加两次 32 B 发布和至少两次 32 B 读取，额外流量下界 0.39%，不含轮询和 PCIe 包头。按 23.56 GB/s 计，每方向的最低附加流量约 0.1 GB/s。总计 2.5 MiB 在约 110 µs 内可传完，若每回合等待约 2–5 µs 就有机会维持约 22–23 GB/s。双向同一内核先发再收，延迟一个迭代读以重叠两方向，避免互等独立 kernel。按设备侧时钟设等待上限，超时或数据不符均失败。PipeBarrier 只保证本核顺序，跨设备可见性必须按样本核对。
