---
doc_id: hikari_pool_exhausted
component_tag: mysql
error_signature: HIKARI_POOL_EXHAUSTED
title: HikariCP 借用超时、连接泄漏与 MySQL 空闲断连
---

## 区分等待与失效
HIKARI_POOL_EXHAUSTED 表示应用在 connectionTimeout 内取不到可用连接。若 active 持续接近上限、idle 为零且等待线程增加，可能是借出未归还、事务过长或慢操作占用。MySQL wait_timeout 管的是服务端非交互连接的空闲时间，断连通常另有连接校验失败记录。

## 从借出栈核对生命周期
检查 [HikariCP](https://github.com/brettwooldridge/HikariCP) 的 leakDetectionThreshold 告警、归还日志与连接持有分布。沿异常返回和提前退出分支检查资源关闭。超阈值只代表持有过久，结合数据库会话、阻塞链和请求结束时间判断是否泄漏。

## 分别复核修复
手工借用的连接按作用域关闭，事务托管资源遵守框架生命周期。对空闲断连核实数据库和代理实际超时，再评估 maxLifetime 与保活。延长等待或扩池不能释放泄漏连接。比较负载结束后的活跃数回落和下次借用的有效性。
