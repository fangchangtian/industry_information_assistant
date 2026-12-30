# 会话历史压缩

普通聊天和附件聊天共用这条链路。Deep Research 检查点及用户级长期记忆保持独立。

## 运行与升级

- 在 backend 下使用项目虚拟环境运行 python -m pytest tests/test_conversation_state.py。
- 使用现有的 DASHSCOPE_API_KEY、DASHSCOPE_BASE_URL 和 DEFAULT_LLM_MODEL。模型需要支持 JSON 对象输出。没有可用密钥时跳过后台压缩。旧摘要及待压缩问答会发给所配置的模型，产生额外调用成本。
- 首次升级前备份数据库，停掉旧版写入进程，预留迁移时间。数据库初始化会给旧 chat_messages 表增加 message_seq，按会话内 created_at、id 回填，并创建唯一索引和 conversation_states 表。PostgreSQL 会在迁移事务内锁表并设置序号非空。旧版写入逻辑不提供序号，不能混跑。
- 既有会话在下一条助手回答保存后检查积压历史。用户仍能查看全量消息。

## 数据流

1. session_service 在会话行锁内分配消息序号，提交后更新 Redis 近期列表。助手消息触发进程内后台任务。
2. compression/policy.py 默认在未压缩原文超过 4000 估算 Token 后选择前缀，目标保留 2000 Token，至少保留最近两轮和尾部未回答的问题。以助手消息作为轮次结束标记。
3. compressor.py 对旧摘要和新增前缀分批生成结构化摘要。单轮过长可拆分为中间批次。所有批次成功后才提交进度，摘要调用期间不占用数据库连接。
4. conversation_state_repository.py 通过唯一主键及版本条件防止旧任务覆盖新摘要。只缓存最近 20 条原文，序号不完整就查数据库。摘要与进度直接读数据库。
5. assembler.py 去除前端预存的当前问题。message_builder.py 在每次在线推理和最终综合时注入摘要、历史及当前问题。超出 CHAT_INPUT_BUDGET 时优先按轮移除最早原文，不改变数据库进度。固定内容仍超限时返回错误。Token 按字符估算，配置需为输出和估算误差保留空间。

## 故障恢复

进程内线程池最多并行两个任务，最多跟踪 128 个会话。同进程同会话的请求合并，跨进程可能重复生成但只有一个版本能够提交。队列已满、进程重启或任务失败后，下一条助手消息可再次触发检查。摘要模型默认最多重试两次。结构校验不能保证所有事实均正确，重要结论应回查原始消息。

可按会话查询压缩进度，无需打印聊天正文。

    SELECT session_id, summarized_until_seq, version FROM conversation_states;

参数见 .env.example。建议 HISTORY_RETAIN_TARGET 小于 HISTORY_COMPRESS_THRESHOLD。
