# 服务接口

`GET /api/plan?capacity=15` 返回默认快照下的完整方案。`POST /api/plan` 支持提交本地记录，`packet` 内仅含 `observations` 和 `outcomes` 列表。

`GET /api/summary` 返回简读版。`GET /api/decisions/<case_id>` 回读对应测量与标准化特征。`GET /api/compare?capacity=15&against=0` 显示两档额度的逐单状态变更。

以下模块证据可通过 `/api/modules/` 下的相同名称访问。

- `lighting_holds`
- `booking_signals`
- `rental_hist_bayes`
- `shoot_holdout`
- `client_mix`
- `gear_reuse`

`GET /api/decisions.csv` 导出本次候选。`POST /api/releases` 接受规划请求的原参数及 `expected_generation`、`run_id`。重试同一个运行标识返回原版本，试图用过期版本登记其他方案返回 409。

## 当班补测

`POST /api/retest-roster` 在 `plan` 参数（`capacity`、`as_of`、可选 `packet`）之外接收 `slot_budget`，返回补测名单。名单只纳入「试探补测能改变席位归属」的缺项单：怎么填都不影响分派的单进入 `inert_cases` 不占名额；两笔单独补测都换不了席位、合起来才换的组合进入 `joint_groups` 并按组占用名额；合同锁单标记 `sealed_lock` 且不入选。`cutoff_day` 为取灯时点。

`POST /api/retests` 接收 `retests` 列表，每条含 `case_id`、`arrived`、`readings`（只接受缺项回填，字段与范围同档案）。`arrived` 晚于取灯时点的回执进 `late` 并按补测前数据分派；及时回执触发完整重算，返回 `seat_changes` 与新的 `run_id`。重算沿用训练冻结日，当班样本不进历史训练。重复回执审计、异值回执隔离。
