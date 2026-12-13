---
doc_id: spring_tx_lock_order
component_tag: spring_tx
error_signature: TX_LOCK_ORDER_RACE
title: 领券并发超卖中 Spring 事务代理与 Redisson 锁释放顺序
---

## 锁提前释放与事务后提交
TX_LOCK_ORDER_RACE 是教学靶场案例标识。若 @Transactional 代理包裹方法，而方法内部获取 Redisson RLock 并在 finally 中 unlock，则方法返回之前锁已释放；事务代理在方法返回之后才提交。下一请求可能取得锁并读取尚未提交的数据，引发重复判断竞态。是否超卖还取决于数据库条件扣减、隔离级别和唯一约束，不能声称单靠这一时序必然超卖。

## 加锁外置的修复模板
在非事务外层先 tryLock，调用另一个 Spring Bean 的事务方法完成检查、条件库存扣减及插入，待代理提交返回后再 unlock。必须经代理调用，避免 self invocation 导致 @Transactional 失效；异常必须传播以触发回滚，按拥有锁的线程条件释放。watchdog 与固定租期解决的是续期，不替代提交和解锁的正确顺序。

## 白盒核验证据
用 search_code_symbol 找出 @Transactional、RLock、tryLock、unlock 与事务写入方法的源码行号，核查代理调用路径。数据库 stock > 0 条件扣减避免超卖，user_id/voucher_id 联合唯一索引防重复下单，事务绑定扣减和插入；Redis 预扣不在 MySQL 事务内，不能假定自动回补。并发时序与失败重试须用独立实验验证；诊断不执行下单或修改数据。
