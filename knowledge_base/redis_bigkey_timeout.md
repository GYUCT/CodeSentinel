---
doc_id: redis_bigkey_timeout
component_tag: redis
error_signature: REDIS_BIGKEY_TIMEOUT
title: Redis 大 Key 全量读取拖慢同分片请求
---

## 单条命令占住执行线程
导出任务对大型 Hash 发起 HGETALL，或一次取出整个集合。遍历元素和构造回复耗时过长，同分片其他轻量命令被迫排队，客户端报 REDIS_BIGKEY_TIMEOUT。单个字符串也可能因值体积过大拖慢传输，需分开判断执行时间和网络时间。

## 限量确认键的规模
先从现有慢日志提取命令和脱敏键名。按 TYPE 选择 HLEN、SCARD、LLEN 或 STRLEN，结合 MEMORY USAGE 的抽样估计。比较同时段服务端慢日志、出口带宽和客户端超时。慢日志不包括把响应发给客户端的时间，不能用它排除传输瓶颈。

## 控制一次读取的工作量
将全量导出改为分批游标读取并限制在途批数，按业务分桶拆分超大集合。游标遍历期间数据可能变化，导出端要处理重复项。用单批回复字节数和同分片小请求的高分位延迟复核。勿为诊断再次拉取全量内容。
