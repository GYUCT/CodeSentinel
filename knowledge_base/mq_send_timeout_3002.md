---
doc_id: mq_send_timeout_3002
component_tag: rocketmq
error_signature: MQ_SEND_TIMEOUT_3002
title: RocketMQ 发送预算耗尽与 Broker 同步刷盘慢
---

## 生产端剩余时间不足
MQ_SEND_TIMEOUT_3002 标记生产者发送耗时超过预算。[Java 客户端](https://github.com/apache/rocketmq/blob/develop/client/src/main/java/org/apache/rocketmq/client/impl/producer/DefaultMQProducerImpl.java) 可能抛出 RemotingTooMuchRequestException。同步刷盘变慢可能消耗等待时间，但该异常本身不足以证明磁盘故障，路由获取、网络与重试也会消耗预算。

## 分清响应状态与本地超时
按业务键关联各次发送、目标 Broker、实际刷盘策略、磁盘等待和存储日志。同步刷盘返回的 [FLUSH_DISK_TIMEOUT](https://rocketmq.apache.org/docs/best-practice-consumer/) 表示刷盘确认超时，与客户端没有拿到响应的现场有区别。检查消息是否已经进入队列。

## 处理结果不确定的请求
先核实业务记录与消息轨迹，使用稳定业务键做幂等和有限补偿。统计各阶段延迟、超时率与重复投递比例，观察磁盘压力消退后能否恢复。仅增加重试次数会放大发送压力，诊断工具不代发消息。
