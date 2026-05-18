# CityAI Simulation

这个仓库用于协作开发 CityAI 城市智能体模拟平台。

当前已接入的人群画像模块位于：

- `modules/shanghai-mobility-personas/`

该模块可以直接打开：

- `modules/shanghai-mobility-personas/index.html`

## 当前模块边界

平台建议按三个模块协作推进：

| 模块 | 负责人 | 当前目标 | 建议目录 |
| --- | --- | --- | --- |
| 空间信息底板 | 吴涛师兄 | 构建道路、轨道、建筑、POI、地块和可达拓扑 | `modules/spatial-base/` |
| 人群画像 | 五月 | 生成人群类型、职业细分、时间节律、行为提示词和模拟规则参数 | `modules/shanghai-mobility-personas/` |
| 行为轨迹模拟 | 邹怡轩师兄 | 把画像规则落到空间底板上，生成真实时空轨迹和群体流动 | `modules/behavior-simulation/` |

## 人群画像模块已交付内容

- 30 类核心上海出行模拟人群画像。
- LBS 校准的 24 小时时间节律。
- 可复制给 LLM agent 的画像提示词。
- LBS 粗职业 × 性别 × 年龄段的 `occupationAtlas`。
- 七普职业中类 × 性别官方计数，以及基于 LBS 代理年龄结构的 `censusOccupationAtlas`。
- 与空间底板、行为模拟模块对接的说明文档。
- 三分钟成果展示视频的人群画像分镜与旁白文档。

先读：

- `modules/shanghai-mobility-personas/START_HERE_给合作者.md`
- `modules/shanghai-mobility-personas/docs/module_integration_readme.md`
- `modules/shanghai-mobility-personas/docs/persona_storyboard_narration.md`

## 协作方式

建议每位合作者从 `main` 分支创建自己的功能分支。

示例：

```powershell
git checkout main
git pull
git checkout -b wutao/spatial-base
```

提交后推送自己的分支：

```powershell
git add .
git commit -m "Add spatial base module"
git push -u origin wutao/spatial-base
```

然后在 GitHub 上发起 Pull Request，由项目负责人或 agent 辅助审阅、合并到整体平台。

## 权限说明

如果合作者已经被加入这个仓库的 collaborator，并拥有 write 权限，就可以直接向本仓库推送自己的分支。

如果没有 write 权限，即使仓库是 public，也不能直接向本仓库推送分支。

这种情况下需要先 fork 仓库，再从自己的 fork 发起 Pull Request。

## 对接约定

空间底板侧建议输出可计算的拓扑层和渲染层：

- 拓扑层：节点、边、道路等级、轨道站点、建筑入口、POI、地块边界、可达方式、开放时间、容量。
- 渲染层：真实地图或三维地图中的道路、建筑、POI 和轨迹图层。

行为模拟侧建议读取人群画像模块中的：

- `data/personas.json`
- `personas[].schedule`
- `personas[].rhythmCalibration`
- `personas[].metrics`
- `personas[].demographics`
- `personas[].llmPrompt`

短期展示建议采用稳定的规则型 agent。

准确表述是：人群画像会生成可交给 LLM agent 的提示词；在当前成果展示中，这些提示词被进一步转译为规则型智能体参数，用于驱动轨迹模拟。