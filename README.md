# PyBSI-AOD

**[中文使用说明 · 快速开始与界面图解](docs/USAGE.md)**

相机采集、逐点占据判定、实时分析和 AOD 共享内存接口。

在 Windows x64 的 Python 3.13 虚拟环境执行以下命令。

```powershell
python -m pip install -r requirements.txt
python app.py --verify-auto
python app.py
```

第二条命令使用模拟相机。首次启动自行生成配置，请在可写目录运行。根据相机另装 PVCAM 驱动及 pyvcam 或 Tucsen SDK 和 Python 绑定。使用 SCPI 时另需对应的 VISA 后端。公开副本不提供 ROI、阈值、设备地址或实验路径。

[三程序联动指南](INTEGRATION.md)

© Hao Lab @ GSCAEP。第三方组件权利归原作者所有。
