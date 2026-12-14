/// 与厂商无关的 AI 对话请求/响应处理工具。
///
/// 之前识图与聊天录入把输出上限写死成 `max_tokens`（500 / 1200），而部分模型
/// （例如强制开启思考的模型）会把输出额度先花在思考内容上，额度被吃光后
/// `content` 变成空串 —— 旧代码解析失败返回 `null`，界面什么都不做，看起来
/// 像“没反应”，实际请求已经计费。
///
/// 这里把所有「怎么发、怎么判失败」的逻辑集中到一处：
/// - 输出额度统一走 `max_completion_tokens`（`max_tokens` 在新接口里已弃用）；
/// - 不使用任何域名/厂商名做判断，任何 OpenAI 兼容服务走同一套逻辑；
/// - 输出被截断（`finish_reason == 'length'`）或正文为空时，自动把额度翻倍重试；
///   仍失败就抛出可读异常，由调用方把错误显示给用户，绝不再静默返回 `null`。
///
/// 这个文件只依赖 `dart:async` / `dart:convert` / `package:http`，方便在
/// 没有 Flutter 环境的 CI 里用 `dart test` 直接测（[request] 里返回假响应即可）。
library;

import 'dart:async';
import 'dart:convert';

import 'package:http/http.dart' as http;

/// 单次请求的输出额度。对只需要返回一小段 JSON 的识图/录入场景足够宽裕，
/// 也能避免小模型把 `max_completion_tokens` 当未知字段拒收。
/// 实测（MiniMax 思考模型 + 真实商品照）：默认思考深度下 2000 都不够用，
/// 限制思考深度后 1346 左右即可完成；这里取一个对两类模型都稳妥的整数。
const int kAiRequestDefaultBudget = 4096;
const int kAiRequestMaxBudget = 16384;
const int kAiRequestMaxAttempts = 2;
const int kAiRequestTimeoutSeconds = 90;

/// 测试连接用的最小请求。
const int kAiConnectionTestBudget = 16;

/// 一次成功调用的结果：提取出的正文 + 最后一次响应里的 finish_reason。
class AiChatCompletion {
  final String content;
  final String? finishReason;
  final Map<String, dynamic> rawBody;

  const AiChatCompletion({
    required this.content,
    this.finishReason,
    this.rawBody = const {},
  });
}

/// 请求没有产出可用正文（空、被截断、或响应形状不对）时抛出。
class AiResponseException implements Exception {
  /// 可直接展示给用户的错误信息。
  final String message;

  /// 最后一次响应里的 finish_reason，便于上层/日志判断原因。
  final String? finishReason;

  const AiResponseException(this.message, {this.finishReason});

  @override
  String toString() => message;
}

/// 构造一次 OpenAI 兼容的 chat/completions 请求体。
///
/// [budget] 是本次尝试要用的输出额度，由 [requestAiChatCompletion] 逐次传入。
/// 这里同时带上 `max_completion_tokens` 与 `max_tokens`：老接口只认后者，
/// 新接口优先用前者（弃用字段被忽略），这样同一个请求体对所有兼容实现都成立。
Map<String, dynamic> aiRequestBody({
  required String model,
  required List<Map<String, dynamic>> messages,
  required int budget,
}) =>
    {
      'model': model,
      'messages': messages,
      'max_completion_tokens': budget,
      'max_tokens': budget,
    };

/// 围绕一次「成功但可能没内容」的响应做重试和校验。
///
/// [request] 接收本次要用的输出额度并返回服务端响应。所有 OpenAI 兼容服务
/// 共用这一套逻辑；遇到 `finish_reason == 'length'` 或正文为空时把额度翻倍
/// 重试一次，两次都拿不到正文就抛出 [AiResponseException]。
Future<AiChatCompletion> requestAiChatCompletion({
  required Future<http.Response> Function(int budget) request,
  int initialBudget = kAiRequestDefaultBudget,
  Duration timeout = const Duration(seconds: kAiRequestTimeoutSeconds),
  int maxAttempts = kAiRequestMaxAttempts,
}) async {
  if (initialBudget <= 0) {
    throw ArgumentError.value(initialBudget, 'initialBudget', 'must be positive');
  }

  var budget = initialBudget;
  AiResponseException? lastError;
  String? lastFinishReason;

  for (var attempt = 0; attempt < maxAttempts; attempt++) {
    final response = await request(budget).timeout(timeout);

    if (response.statusCode != 200) {
      final message = _extractErrorMessage(response.bodyBytes);
      final text = message.isNotEmpty
          ? 'HTTP ${response.statusCode}：$message'
          : 'HTTP ${response.statusCode}';
      throw AiResponseException(text);
    }

    final parsed = parseChatCompletionBody(response.bodyBytes);
    final finishReason = parsed.finishReason;
    lastFinishReason = finishReason;
    final content = parsed.content;

    if (finishReason == 'length') {
      lastError = AiResponseException(
        '模型输出被截断（finish_reason=length，输出额度 $budget 不足）',
        finishReason: finishReason,
      );
      budget = _nextBudget(budget);
      continue;
    }

    if (content.trim().isEmpty) {
      lastError = AiResponseException(
        '模型没有返回内容（content 为空，可能思考占满了输出额度或服务异常）',
        finishReason: finishReason,
      );
      budget = _nextBudget(budget);
      continue;
    }

    return parsed;
  }

  throw lastError ??
      AiResponseException(
        '模型没有返回内容（content 为空）',
        finishReason: lastFinishReason,
      );
}

/// 把响应 JSON 拆成 `content` 与 `finish_reason`。响应不是合法 JSON 或缺字段时
/// 抛出 [AiResponseException]，而不是让调用方在解构 `late` 变量时崩掉。
///
/// 入参用字节而不是 `response.body`：`package:http` 在没有 charset 的响应上会按
/// latin1 解码，中文正文（和报错信息）会变成乱码；字节按 UTF-8 解码才正确。
AiChatCompletion parseChatCompletionBody(List<int> bodyBytes) {
  final dynamic decoded;
  try {
    decoded = jsonDecode(utf8.decode(bodyBytes, allowMalformed: true));
  } catch (_) {
    throw const AiResponseException('服务返回的内容不是合法 JSON');
  }

  if (decoded is! Map<String, dynamic>) {
    throw const AiResponseException('服务返回的内容不是 JSON 对象');
  }

  final choices = decoded['choices'];
  if (choices is! List || choices.isEmpty) {
    throw const AiResponseException('服务返回中没有 choices');
  }

  final choice = choices.first;
  if (choice is! Map<String, dynamic>) {
    throw const AiResponseException('服务返回的 choices 格式不正确');
  }

  final message = choice['message'];
  final content = switch (message) {
    final Map<String, dynamic> m => m['content'],
    _ => null,
  };

  return AiChatCompletion(
    content: content is String ? content : '',
    finishReason: choice['finish_reason'] as String?,
    rawBody: decoded,
  );
}

/// 从非 200 响应里提取可读的错误信息；解析不了就返回空串。
String _extractErrorMessage(List<int> bodyBytes) {
  try {
    final decoded = jsonDecode(utf8.decode(bodyBytes, allowMalformed: true));
    if (decoded is Map<String, dynamic>) {
      final error = decoded['error'];
      final fromError = error is Map<String, dynamic> ? error['message'] : null;
      final msg = fromError ?? decoded['message'];
      if (msg is String && msg.isNotEmpty) return msg;
    }
  } catch (_) {
    // 错误响应不一定是 JSON，忽略。
  }
  return '';
}

int _nextBudget(int budget) {
  final doubled = budget * 2;
  return doubled > kAiRequestMaxBudget ? kAiRequestMaxBudget : doubled;
}
