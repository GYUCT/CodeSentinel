---
doc_id: mysql_implicit_cast
component_tag: mysql
error_signature: MYSQL_IMPLICIT_CAST
title: MySQL 字符串索引列与整数绑定参数发生隐式转换
---

## 看似有索引却扫描大量行
手机号字段定义为 VARCHAR，Mapper 却按整数绑定查找值。MySQL 的[数值比较规则](https://dev.mysql.com/doc/refman/8.4/en/type-conversion.html)允许多个不同字符串转换为同一个数，此时很难按原字符串索引直接定位。MYSQL_IMPLICIT_CAST 还可能伴随前导零丢失和错误匹配。

## 核对实际入参
从表定义、Java 字段、JDBC 参数类型与预编译日志还原比较双方。对比相同业务输入按字符串和数值绑定时的只读 EXPLAIN，记录访问方式、key 和 rows。日志中替换好的 SQL 文本可能掩盖驱动实际传入的类型。

## 校正类型后验证
业务编号全链路按字符串处理，避免在索引列一侧套转换函数。覆盖前导零、超长编号和空值测试，分别核对返回集合与扫描规模。若类型一致仍慢，再检查组合索引顺序、选择性和排序开销。
