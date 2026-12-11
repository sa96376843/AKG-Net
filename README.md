# AKG-Net

本仓库保存代码、必要依赖、配置、许可证和数据获取说明。实验结果、预测、运行日志、模型权重、论文与成品图不随源码上传，生成文件由 .gitignore 排除。

## 运行入口

安装 requirements.txt，运行 python download_assets.py 获取两份官方输入数据，再运行 python run_experiments.py --dry-run 检查配置。训练由 run_experiments.py 启动，单次训练入口为 train_chestmnist.py，迁移入口为 transfer_pneumonia.py。使用 AKG_DATA_DIR、AKG_RESULTS_DIR、AKG_REPORT_DIR 配置本地路径。

训练、评价和绘图脚本需要先准备其声明的输入；结果检查脚本需要本地已生成的预测、指标或检查点。历史归档验证器依赖的结果清单不随这次代码版分发。

## 同步范围

2026-12-12 更新本地实现并移除仓库当前版本中的生成文件。本次核对源码语法、文件范围与上传哈希，没有重新执行完整训练。既有数据划分、模型参数与评价逻辑保留，原始数据遵循其来源条款。
