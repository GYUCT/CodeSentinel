---
doc_id: jvm_thread_pool_oom
component_tag: concurrency
error_signature: JVM_THREAD_POOL_OOM
title: Java 线程池无界任务队列与堆内存耗尽
---

## 任务滞留在队列
JVM_THREAD_POOL_OOM 的一种路径是生产速率长期超过消费能力，未显式限制容量的 LinkedBlockingQueue 持续保存 Runnable 及其引用。核心线程忙时，新任务通常先入队，因此即使 maximumPoolSize 很大也未必扩容，最终可见 OutOfMemoryError 和 Java heap space。

## 识别真正占用堆的对象
对照提交量、完成量、队列深度、最老等待时长、活跃线程和 GC 后堆占用。利用已有堆分析结果确认引用链是否从工作队列指向请求体或大批量参数。若错误是无法创建原生线程，则另查线程数量、进程限制与本地内存。

## 建立可承受的排队上限
结合单任务保留内存和延迟目标为 [ThreadPoolExecutor](https://docs.oracle.com/en/java/javase/23/docs/api/java.base/java/util/concurrent/ThreadPoolExecutor.html) 选择有界队列。根据业务采用限流、显式拒绝或可追踪的持久化等待。验证慢下游期间的堆峰值、拒绝计数与恢复时间，重要订单任务不能静默丢弃。
