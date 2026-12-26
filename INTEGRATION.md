# 三程序联动指南

[一维 AOD 工作台](https://github.com/ChoLit/AODStudio-1D) 负责生成和播放波形。[PyBSI](https://github.com/ChoLit/PyBSI-AOD) 读取相机、判定占据并发布首帧。[Atom Workbench](https://github.com/ChoLit/AtomWorkbench) 离线分析 PyBSI 保存的实验目录，不参与实时控制。三个程序独立安装，分别见各自 README。

## 从离线检查到第一轮

1. 在工作台生成一维静态阵列，用虚拟装载核对位点方向和重排列结果。初次调试先断开功放输入，核对量程与触发。示例不含任何设备标定。
2. 在 PyBSI 设置相机、曝光、每周期 3 帧、25 个 ROI 和逐点阈值。确认 ID0 对应工作台第一个频点，用已知单点核对方向。F1 是搬运前，F2 是恢复初态后的图像，F3 按实验定义使用。50 轮共 150 帧。
3. 两端运行在同一台 Windows 电脑、同一用户会话，核对共享名 atom_share_memory 和字节偏移 0。打开 PyBSI 的 AOD 自动联动。在工作台持续输出初态并开放脚本接口，等待热稳定。
4. 在 AODStudio-1D 根目录执行 `python lan_tasks.py preview --plan centerAll.json`。示例按每轮 F1 的装载数 K 居中压紧，targets 中的 1 为占位。移动 100 µs，清空等待 400 µs，仅为示例。保留全部装载原子是算法目标，实际存活需在 F2 检验。
5. 如需 HB5 队列，使用支持 ssl.HAS_PSK 的 Python 3.13+。两端用 --key 指向仓库外同一份 32 字节随机密钥，--host 指定服务地址，默认回环地址。仅在受信任网络开放 TCP 48631。实验端执行 `python lan_tasks.py serve`，控制端执行 `python lan_tasks.py enqueue --plan centerAll.json`。跨机时给每条联网命令追加上述参数。
6. 确认外部时序停止、X0 低、下一帧为 F1，才执行 `python lan_tasks.py start --job ID --timing-stopped`。将 ID 换为返回的任务号。用 `python lan_tasks.py watch --job ID` 确认工作台 ready、相机 armed、完成数 0，再手动启动时序。队列不能停止外部时序。
7. 设计时序为 F1 发布后 X0 高电平读取占据并准备波形，EXT0 上升沿触发搬运，恢复初态后拍 F2。曾观察到 X0 高电平期间功率变化，首次实机运行请用示波器同屏核对 X0、EXT0 和光功率。若提前切段或帧错位，停止外部时序并排查。
8. 完成后停止外部时序，用 `python lan_tasks.py fetch --job ID` 取回任务结果。另在 Atom Workbench 打开 PyBSI 保存的实验目录，核对周期、帧对、位点顺序和目标判据。优先使用 occupancy.csv，重算阈值时另需计数或图像。

## 比较结果

固定 N 时分别报告有效轮满阵率、全部尝试成功率和区外残留。注明装载不足、无效轮怎样处理。动态 K 时逐轮按 F1 定义中心目标，按 K 分组，单列空装载轮。固定目标分析不能直接代替动态 K 判定。仅在分母和成功定义相同时比较结果。

实验目录、设备配置、校准、密钥和日志请保存在版本库外。
