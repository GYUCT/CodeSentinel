---
doc_id: spring_self_invocation
component_tag: spring_tx
error_signature: SPRING_SELF_INVOCATION
title: Spring 同类自调用绕过事务代理
---

## 注解方法没有经过拦截
在默认代理模式下，入口方法用 this.saveOrder() 调用同一对象上的 @Transactional 方法。调用未穿过 Spring 代理，内部方法声明的事务属性不会由这次调用触发。SPRING_SELF_INVOCATION 在外层没有事务时可能表现为部分写入已提交。

## 追踪调用路径
检查 Bean 获取方式、调用者和目标对象，结合事务拦截日志确认是否发生 begin、commit 或 rollback。外层已在事务内时，内部代码通常仍在原事务中执行，只是预期的独立传播规则可能未生效。还要核对异常是否在代理边界前被捕获。

## 建立可验证的边界
将需要独立拦截的方法提取到另一个 Bean，由入口经注入的代理调用，或明确使用编程式事务。测试中让第二次写入抛出运行时异常，待入口返回后从独立连接核对首笔写入是否撤销。参考 [Spring 事务代理](https://docs.spring.io/spring-framework/reference/data-access/transaction/declarative/annotations.html)。
