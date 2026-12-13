---
doc_id: lua_script_busy_5001
component_tag: redis
error_signature: LUA_SCRIPT_BUSY_5001
title: Redis Lua 预扣脚本执行过久与 BUSY 响应
---

## 脚本占用与客户端超时
库存预扣脚本逐项扫描活动历史，数据增长后一次执行持续过久。LUA_SCRIPT_BUSY_5001 标记其他客户端收到 [BUSY](https://redis.io/docs/latest/develop/reference/errors/common/busy/) 的窗口。超过忙碌阈值不会自动回滚脚本，原调用方超时后仍可能发生扣减。

## 关联脚本版本
将服务端慢脚本日志中的摘要、时间与应用 EVALSHA 调用对齐，核查对应版本的循环、集合遍历和返回大小。对比问题券与普通券的集合基数。仅有客户端读超时时还需排除网络和连接池等待。

## 缩短原子操作
将无界遍历移出预扣路径，保留必要的资格校验、去重和库存变更。对结果未知的请求先按业务键核对记录，再决定是否重试。已修改数据的脚本不能安全强停，诊断阶段禁止杀脚本或补扣。复核最长执行时间和重复请求下的库存一致性。
