---
doc_id: mysql_deep_pagination
component_tag: mysql
error_signature: MYSQL_DEEP_PAGINATION
title: MySQL 大偏移分页中的索引扫描与回表放大
---

## 跳过的记录也有成本
订单列表按创建时间倒序取固定条数，LIMIT offset, size 的偏移量持续增加。即使索引满足排序，执行器也需读取并丢弃前面的候选。非覆盖查询还可能对大量跳过的记录回表，触发 MYSQL_DEEP_PAGINATION。

## 比较浅页与深页
固定筛选条件、返回列和每页条数，对照不同偏移的慢日志 Rows_examined、Rows_sent 与延迟。核对执行计划是否使用相同索引。若第一页同样很慢，应先检查过滤条件、排序和索引匹配。计划估计值不能充当实测扫描量。

## 改用稳定游标
连续浏览可保存末条记录的 create_time 和 id，下一页按相同复合顺序从边界之后取数。唯一键打破同一时间的并列。必须跳页时可先通过覆盖索引取主键再关联详情，减少取整行的代价，但仍需扫描偏移。验证并发插入下的重复与漏读。
