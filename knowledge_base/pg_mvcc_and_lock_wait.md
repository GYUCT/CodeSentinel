---
doc_id: pg_mvcc_lock_wait
component_tag: concurrency
error_signature: PG_LOCK_TIMEOUT_55P03
title: PostgreSQL 行锁等待、MVCC 长事务与连接池耗尽
---

## PG_LOCK_TIMEOUT_55P03 行锁等待
PG_LOCK_TIMEOUT_55P03 是本靶场对 PostgreSQL SQLSTATE 55P03 的告警标签；55P03 为 lock_not_available，可见于无法及时获得锁等情形，需保留真实错误文本和配置。先查 pg_stat_activity 的 wait_event_type、wait_event、xact_start 与 pg_blocking_pids(pid)，关联 pg_locks 找阻塞者。不能仅从客户端请求超时推断数据库行锁。

## 长事务、MVCC 与 VACUUM
旧快照可能延长历史行版本的保留时间，使 VACUUM 无法及时回收仍可能被可见性规则需要的死元组，表现为表膨胀与 IO 上升。查看 pg_stat_user_tables 的 n_live_tup、n_dead_tup、seq_scan、idx_scan 和事务年龄；这些统计是估计值，不能替代实际查询证据。普通 SELECT 与行锁的相互作用需按锁类型判断，不应笼统声称所有查询都会阻塞 VACUUM。

## 连接池与只读探针边界
阻塞链与长事务可能长时间占用连接，导致应用连接池等待；还须排除连接泄漏、池大小和慢请求。explain_sql 使用 SET TRANSACTION READ ONLY 后执行 EXPLAIN (FORMAT JSON)，不执行 ANALYZE；inspect_pg_indexes 查询 pg_indexes 与 pg_stat_user_tables。终止会话、调整池参数、VACUUM 或创建索引均属于另行授权的修复操作，不由本诊断 MCP 执行。

参考：[PG 只读事务](https://www.postgresql.org/docs/current/sql-set-transaction.html)、[PG EXPLAIN](https://www.postgresql.org/docs/current/sql-explain.html)。
