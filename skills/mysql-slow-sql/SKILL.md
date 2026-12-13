---
name: mysql-slow-sql
description: 使用只读执行计划、联合索引与回表证据定位 MySQL 慢查询。
tags:
  - mysql
  - slow-sql
  - explain
---

# MySQL 慢查询诊断 SOP

## 1. 固定调查范围

取得脱敏后的原始 SQL、绑定参数类型、调用时间窗、表结构、现有索引及慢日志片段。
记录数据量与耗时分布，区分数据库耗时、连接池排队和应用端等待。
未取得真实计划时，不把“缺索引”写成已经证实的根因。

## 2. 采集真实只读证据

先确认目标是 MySQL。普通计划使用下列语法；不要把 PostgreSQL 的
EXPLAIN (FORMAT JSON) 语法直接发给 MySQL。

~~~sql
SHOW CREATE TABLE orders;
SHOW INDEX FROM orders;
EXPLAIN FORMAT=JSON
SELECT id, user_id, created_at
FROM orders
WHERE user_id = 123
ORDER BY created_at DESC
LIMIT 20;
~~~

EXPLAIN FORMAT=JSON 返回 JSON 计划。EXPLAIN ANALYZE 会实际运行查询，初次排查先使用普通
EXPLAIN；如确需测实际执行，再评估数据规模与执行环境。[MySQL EXPLAIN 文档](https://dev.mysql.com/doc/refman/8.0/en/explain.html)

## 3. 对照联合索引与回表

- 从真实索引列序核对最左前缀，检查过滤列、等值/范围条件与排序列是否匹配；不要只凭 SQL 字面顺序判断。
- 记录所用 key、used_key_parts、access_type、rows_examined_per_scan、filtered，
  以及排序/临时表线索；把估算值与慢日志的实际扫描行数分开记录。
- 核对查询所需列是否被索引覆盖。InnoDB 二级索引包含主键，取其他非覆盖列可能需要回表；
  回表代价还取决于命中行数与缓存，不可仅凭存在二级索引认定一定慢。
- 检查隐式类型转换、函数包裹索引列和低选择性条件，再结合完整计划验证其影响。

## 4. 形成可审计结论

按“SQL 与源码位置 → 当前索引 → 计划字段 → 慢日志 → 候选改法”记录证据链。
索引调整或 SQL 改写只作为建议，另行在测试环境比较计划、结果一致性与耗时。
本 SOP 不自动执行建索引、修改数据或锁行语句。若证据不足，列出缺少的具体字段和下一条只读调查动作。
