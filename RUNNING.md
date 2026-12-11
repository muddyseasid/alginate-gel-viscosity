# 本地运行

当前项目为 Python 3.11 纯标准库工程（零第三方依赖），当前执行环境不提供 Docker，无需创建 `.venv`，也不要运行 `pip` / `uv install` 或 `docker compose`。

直接运行测试（0 秒启动）：

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

若当前环境已预装 `pytest`，也可直接运行：

```sh
PYTHONPATH=src python3 -m pytest -q
```

请优先使用仓库自带的 CLI 子命令（如 `demo`/`run`、`bench`、`fuzz`/`fault-replay`、`night-replay`/`batch`、`scale`）进行终端探测、压测与对抗验证；启动服务时直接沿用 README 里的本地命令，去掉 `docker compose exec -T app`。

夜班组批/重启续算对抗验证（含 1000 釜预算，约 4 秒）：

```sh
PYTHONPATH=src python3 -m alginate_gel_viscosity night-replay
# 只跑组批/重启断言、跳过千釜负载：
PYTHONPATH=src python3 -m alginate_gel_viscosity night-replay --no-scale
# 单独的千釜延迟/内存闸门：
PYTHONPATH=src python3 -m alginate_gel_viscosity scale --vats 1000
```
