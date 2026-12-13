---
doc_id: pg_bloat_autovacuum
component_tag: concurrency
error_signature: PG_BLOAT_AUTOVACUUM
title: PostgreSQL 死元组积累、表膨胀与索引访问退化
---

## 删除后访问成本上升
PG_BLOAT_AUTOVACUUM 对应大量更新或删除后，旧版本暂时留在堆中的情形。表的物理页数不会随可见行数等比例缩小。可见性映射中的标志被清除后，Index Only Scan 也可能需要更多回表检查，扫描延迟上升。

## 查清回收进度
比较 pg_stat_user_tables 中 n_dead_tup、n_live_tup、last_autovacuum 和 autovacuum_count 的变化，关联关系大小、长事务及复制槽保留范围。死元组统计只是估计值。核对已有执行记录中的 Heap Fetches 和缓冲读量，排除当前锁等待或计划变化。

## 判断维护是否奏效
依据写入速率评估自动清理触发条件，核实是否存在长期阻碍回收的快照。[常规 VACUUM](https://www.postgresql.org/docs/current/routine-vacuuming.html) 主要让空间可复用，文件大小未下降不能单独判定失败。复核同查询的读页数和延迟，维护、重建或终止会话均需独立安排。
