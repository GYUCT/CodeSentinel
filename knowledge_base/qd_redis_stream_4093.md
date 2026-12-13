---
doc_id: qd_redis_stream_4093
component_tag: redis
error_signature: QD-STREAM-4093
title: 券达 Redis Stream 消费者停读与未投递积压
---

## 消息尚未交给消费者
QD-STREAM-4093 是本靶场的组级告警。生产端持续追加订单，转发进程宕机后没有实例读取新消息。此时消费组的 last-delivered-id 停滞，lag 上升，pending 可以保持为零。尚未投递的订单没有进入 PEL，因此核对下游确认记录无法解释这段缺口。

## 对齐组名和时间窗
连续采样同一条流的 XINFO GROUPS、XINFO CONSUMERS 和 XPENDING，比较生产速率、读游标、消费者最近活动与进程重启时间。消费者名称可以在进程退出后留存。若读游标仍前进，需比较处理吞吐与新增量。部分重设位点或裁剪场景下 [lag 可能为空](https://redis.io/docs/latest/commands/xinfo-groups/)，此时不能填零。

## 验证恢复
由值班人员核对部署、副本数量和订阅配置，恢复原组读取新消息。观察读游标追上生产端，核对订单流水是否连续。若 pending 随后上升，再查处理与确认环节。只读诊断不移动组位点，也不对未投递消息发起认领。
