---
name: redis-stream-backlog
description: 通过消费者组、XPENDING 与日志证据区分未投递积压、未 ACK 和故障重试。
tags:
  - redis
  - stream
  - pending
---

# Redis Stream 未 ACK 积压诊断 SOP

## 1. 固定 Stream、组与时间窗

从应用配置确认真实 stream key、group、consumer 名称、消费线程和 ACK 路径。
记录调查时间、业务处理的幂等键与消费者最近错误日志；示例中的名称必须替换成真实配置。

## 2. 先取只读快照

~~~text
XLEN orders-stream
XINFO GROUPS orders-stream
XINFO CONSUMERS orders-stream order-group
XPENDING orders-stream order-group
XPENDING orders-stream order-group - + 20
XPENDING orders-stream order-group IDLE 60000 - + 20
~~~

XPENDING 汇总给出待确认条目及消费者分布；明细可核对消息 ID、所属消费者、空闲时间和投递次数。
每批限制条数，并保留采样时间，避免将不同时间的结果拼成一个快照。[Redis XPENDING 文档](https://redis.io/docs/latest/commands/xpending/)

## 3. 区分三种积压

- 用组状态区分尚未投递给该组的消息和已经投递但未 ACK 的 PEL；XLEN 是 Stream 长度，
  不能直接当成该消费者组的未消费数量。
- 大量长期 pending 且消费者无进展：对照消费线程退出、超时、数据库失败和 ACK 未到达的日志，
  用消息 ID 串起实际调用链。网络故障或消费者退出后，不凭口头结论认定处理成功。
- 对长时间空闲、反复投递的消息，使用 XRANGE 限量读取对应 ID 的数据，
  对照异常栈和幂等检查；区分毒消息、下游慢与已提交但 ACK 丢失。

## 4. 检查恢复与死信路径

检查应用是否读取历史 pending、是否有超时接管策略、重试次数上限和应用自建死信 Stream。
Redis Stream 不会替业务自动实现死信规则；用代码和真实死信条目确认是否存在这条路径。
XACK、XCLAIM、XAUTOCLAIM、XDEL 等会改变状态，本轮只形成恢复建议，不自动 ACK、接管或删除消息。

## 5. 输出证据链

按“消息 ID → PEL/消费者状态 → 处理日志 → 提交/ACK 代码位置 → 重试/死信证据”写结论。
如需进一步恢复，明确幂等前提与待人工执行的动作；恢复后再次采样相同指标比较变化。
