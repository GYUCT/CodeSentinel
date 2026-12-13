---
doc_id: mysql_slow_sql_index
component_tag: mysql
error_signature: SLOW_SQL_HIDDEN
title: 慢查询执行计划、联合索引与回表放大诊断
---

## SLOW_SQL_HIDDEN 与缺失联合索引
本手册是 M4 靶场排障知识。先在真实慢日志定位 SLOW_SQL_HIDDEN、完整 SQL、耗时与参数，再核查表结构和数据分布。“missing_composite_index”是日志线索，必须与真实执行计划交叉核验。MySQL EXPLAIN 中 type=ALL 表示全表扫描，可能与过滤条件缺索引有关；小表扫描也可能是优化器合理选择，不能单凭 ALL 判定故障。

## 联合索引最左前缀、排序与回表
例如按 user_id 过滤并按 create_time 排序，可检查联合索引 (user_id, create_time) 是否匹配实际条件。最左前缀缺失、范围条件、隐式类型转换、对索引列施加函数都可能影响索引路径，需以当前数据库版本与执行计划为准。Using filesort 表示排序未由索引顺序直接满足，不等于一定使用磁盘；观察扫描行数、返回行数与排序规模。二级索引命中后大量回表可能放大随机 IO，覆盖索引可减少回表但有维护成本。

## 验证与执行边界
比较同参数的扫描行数、索引选择和耗时，记录索引变更前后证据，避免仅凭估计成本宣称性能提升。M4 的 explain_sql 是 PostgreSQL 探针，返回 PG 的节点与计划 JSON，不能据此编造 MySQL 的 type/Extra 字段。索引创建和压测写入须另行授权；诊断工具只读，禁止 EXPLAIN ANALYZE 与写 SQL。
