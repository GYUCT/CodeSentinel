---
doc_id: spring_checked_ex_no_rollback
component_tag: spring_tx
error_signature: SPRING_CHECKED_EX_NO_ROLLBACK
title: Spring 受检异常传播后事务仍提交
---

## 方法报错但数据已落库
事务代理已经开启事务，业务写入后读取附件抛出 IOException。按 Spring 常见默认规则，RuntimeException 与 Error 触发回滚，受检异常通常不会。SPRING_CHECKED_EX_NO_ROLLBACK 需要结合实际全局策略和方法规则判断，不能只看方法声明的 throws。

## 核对传播到代理的异常类型
查看事务日志和异常链，找到最终穿过方法边界的类型。若内部捕获异常并返回失败对象，代理可能看到正常返回。若根本没有开启事务，应转查自调用、对象创建方式和事务管理器。核查 [rollbackFor 与 noRollbackFor](https://docs.spring.io/spring-framework/reference/data-access/transaction/declarative/rolling-back.html) 的有效匹配。

## 对齐业务失败语义
对必须原子撤销的受检异常明确声明按类型回滚，并让异常穿过边界。为预期提交的业务提示单独测试。验证失败分支中所有本地表的最终状态，同时核对文件和外部服务的副作用，这些资源通常不受本地事务管理。
