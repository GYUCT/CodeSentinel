---
doc_id: qd_redis_stream_4092
component_tag: redis
error_signature: QD-STREAM-4092
title: 券达异步订单 Redis Stream 未 ACK 积压历史案例
---

## QD-STREAM-4092 历史根因证据
来源：M4 施工单规定的券达教学靶场历史案例，非生产事故实测记录。该案例采用 Redis Stream 向 RocketMQ 转发的异步领券订单链路；不同部署可能只启用其中一种队列，应先查配置与代码，不能套用拓扑。
案例中 RocketMQ Broker 短暂抖动，转发消费者未完成下游确认，因而未执行 XACK；消息留在 Redis Stream 消费者组的 PEL。XPENDING 持续超过案例阈值，触发 QD-STREAM-4092 告警。历史根因证据是“Broker 故障日志、未 XACK 的投递记录、同组 pending 与 idle 增长”三者对应；仅凭错误码不能证明当前线上仍是这一根因。

## 真实只读核验与反证
先 TYPE 确认键类型，再 XLEN 与 XINFO GROUPS 核验长度、组、pending 与 lag。XPENDING stream group 查看总量、最早/最晚 ID；XPENDING stream group - + 20 返回消费者、idle 毫秒和投递次数。组名必须来自当前环境。XLEN 大不等于 PEL 大；lag 表示未投递，pending 表示已投递未 ACK，二者不可混淆。结合 Broker 时间窗日志与消费者异常确认转发故障；若 pending 为零，应转查未投递积压而非照搬此案例。

## 恢复边界与验证
恢复由有写权限的受控接管任务执行 XAUTOCLAIM，筛选达到 idle 阈值的消息，依据业务订单 ID 幂等重放，数据库 user_id/voucher_id 联合唯一索引兜底。业务事务提交后才能 XACK。诊断 MCP 不执行 XAUTOCLAIM、XACK 或重放。恢复后应验证 pending 下降、订单只生成一次、失败轨迹仍可查，不能直接删除 Stream 消除告警。

参考：[Redis XPENDING](https://redis.io/docs/latest/commands/xpending/)。
