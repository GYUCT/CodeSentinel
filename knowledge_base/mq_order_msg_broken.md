---
doc_id: mq_order_msg_broken
component_tag: rocketmq
error_signature: MQ_ORDER_MSG_BROKEN
title: RocketMQ 订单事件分区错位与局部顺序
---

## 同一业务键出现逆序
MQ_ORDER_MSG_BROKEN 的典型现象是同笔订单的状态事件到达顺序颠倒。普通消息分布在多个 MessageQueue，跨队列没有全局顺序承诺。即便每个队列单独串行处理，也无法据此恢复跨分区的发送先后。

## 核对顺序在哪一步丢失
按业务键比对事件版本号、生产者实例、发送完成时间、消息组、队列和消费完成时间。不同队列的 offset 不能直接相减。先确认发送端是否串行，再检查路由是否稳定，最后排查监听器是否把工作并发转交给线程池。

## 约束到订单维度
按版本选择稳定的订单分区键或 [FIFO 消息组](https://rocketmq.apache.org/docs/featureBehavior/03fifomessage/)，确保同组生产顺序明确并按序消费。用业务版本校验、重复投递和重试场景验证状态机。不同订单允许并行，避免无意中将所有事件压到单队列。
