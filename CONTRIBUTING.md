# 协作流程

## 推荐分支

- `main`: 稳定整合分支。
- `wutao/spatial-base`: 空间底板模块。
- `may/persona-module`: 人群画像模块。
- `zouyixuan/behavior-simulation`: 行为轨迹模拟模块。
- `video/demo-storyboard`: 三分钟成果视频脚本、分镜和素材组织。

## 基本流程

1. 从 `main` 拉最新代码。
2. 创建自己的功能分支。
3. 在对应模块目录内修改。
4. 本地确认页面、脚本或文档能打开。
5. 推送分支到 GitHub。
6. 发起 Pull Request。
7. 由负责人或 agent 审查后合并。

## 分支推送权限

公开仓库不等于任何人都能直接推送分支。

直接推送到 `github.com/xuanniao57/CityAI-simulation` 需要 write 权限。

没有权限的合作者应使用 fork + Pull Request。

## 模块边界

请尽量把各自成果放在对应目录，减少互相覆盖：

- 空间底板：`modules/spatial-base/`
- 人群画像：`modules/shanghai-mobility-personas/`
- 行为模拟：`modules/behavior-simulation/`
- 展示视频：`docs/video-demo/`

跨模块接口变更请同步更新根目录 `README.md` 或各模块 README。