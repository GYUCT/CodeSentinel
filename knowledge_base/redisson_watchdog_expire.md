---
doc_id: redisson_watchdog_expire
component_tag: concurrency
error_signature: REDISSON_WATCHDOG_EXPIRE
title: Redisson 看门狗续期中断导致锁提前过期
---

## 临界区执行中失去所有权
REDISSON_WATCHDOG_EXPIRE 的风险在于持锁者仍在工作，Redis 中的锁却已过期。使用自动续期时，JVM 长时间 Stop The World 暂停或网络隔离可能让续期错过剩余 TTL，其他实例随后能获得同一把锁。原线程恢复后不会自动停止业务代码。

## 区分租期与提前解锁
检查实际加锁重载、显式 leaseTime 和 [看门狗配置](https://redisson.pro/docs/data-and-services/locks-and-synchronizers/)。固定租期到期应单独分析。将 GC 暂停起止、续期失败日志、锁键剩余时间和另一实例获锁时间对齐。若有正常 unlock 发生在数据库提交前，另查事务边界。

## 防止过期持有者写入
缩短临界区，排查长暂停和调度延迟。写入端应使用条件更新、唯一约束或可校验的递增令牌拒绝过期操作。释放前核对当前线程所有权，不能强删其他实例的锁。测试暂停恢复后旧请求是否仍能覆盖新结果。
