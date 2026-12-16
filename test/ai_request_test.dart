import 'dart:convert';
import 'dart:typed_data';

import 'package:http/http.dart' as http;
import 'package:flutter_test/flutter_test.dart';

import 'package:nestback/utils/ai_request.dart';

/// package:http's Response() encodes a String body as latin1 by default; API
/// responses are UTF-8, so build test responses explicitly.
http.Response _json(String body, int status) =>
    http.Response.bytes(Uint8List.fromList(utf8.encode(body)), status);

String _okBody(String content, {String finishReason = 'stop'}) => jsonEncode({
      'choices': [
        {
          'index': 0,
          'finish_reason': finishReason,
          'message': {'role': 'assistant', 'content': content},
        },
      ],
    });

void main() {
  group('aiRequestBody', () {
    test('sends the budget as max_completion_tokens', () {
      final body = aiRequestBody(
        model: 'some-model',
        messages: [
          {'role': 'user', 'content': 'hi'},
        ],
        budget: 4096,
      );
      expect(body['max_completion_tokens'], 4096);
      expect(body['model'], 'some-model');
    });

    test('keeps max_tokens as a fallback for older OpenAI-compatible servers', () {
      final body = aiRequestBody(
        model: 'some-model',
        messages: const [],
        budget: 4096,
      );
      expect(body['max_tokens'], 4096);
    });
  });

  group('requestAiChatCompletion', () {
    test('returns content when the model finished normally', () async {
      final seen = <int>[];
      final result = await requestAiChatCompletion(
        request: (budget) async {
          seen.add(budget);
          return _json(_okBody('{"name":"牛奶"}'), 200);
        },
      );
      expect(result.content, '{"name":"牛奶"}');
      expect(result.finishReason, 'stop');
      expect(seen, [kAiRequestDefaultBudget]);
    });

    test('retries with a doubled budget when the output was truncated', () async {
      final seen = <int>[];
      final result = await requestAiChatCompletion(
        request: (budget) async {
          seen.add(budget);
          if (seen.length == 1) {
            return _json(
              _okBody('', finishReason: 'length'),
              200,
            );
          }
          return _json(_okBody('{"name":"牛奶"}'), 200);
        },
      );
      expect(seen, [kAiRequestDefaultBudget, kAiRequestDefaultBudget * 2]);
      expect(result.content, '{"name":"牛奶"}');
    });

    test('retries when content is empty even if finish_reason is stop', () async {
      final seen = <int>[];
      final result = await requestAiChatCompletion(
        request: (budget) async {
          seen.add(budget);
          if (seen.length == 1) {
            return _json(_okBody('   '), 200);
          }
          return _json(_okBody('{"name":"面包"}'), 200);
        },
      );
      expect(seen.length, 2);
      expect(result.content, '{"name":"面包"}');
    });

    test('throws a readable error instead of returning null when truncated twice', () async {
      await expectLater(
        requestAiChatCompletion(
          request: (budget) async =>
              _json(_okBody('', finishReason: 'length'), 200),
        ),
        throwsA(
          isA<AiResponseException>()
              .having((e) => e.message, 'message', contains('截断'))
              .having((e) => e.finishReason, 'finishReason', 'length'),
        ),
      );
    });

    test('throws a readable error when content is empty twice', () async {
      await expectLater(
        requestAiChatCompletion(
          request: (budget) async => _json(_okBody(''), 200),
        ),
        throwsA(
          isA<AiResponseException>()
              .having((e) => e.message, 'message', contains('没有返回内容')),
        ),
      );
    });

    test('does not retry on HTTP errors and surfaces the server message', () async {
      var calls = 0;
      await expectLater(
        requestAiChatCompletion(
          request: (budget) async {
            calls++;
            return _json(
              jsonEncode({
                'error': {'message': 'invalid api key'}
              }),
              401,
            );
          },
        ),
        throwsA(
          isA<AiResponseException>().having(
            (e) => e.message,
            'message',
            allOf(contains('401'), contains('invalid api key')),
          ),
        ),
      );
      expect(calls, 1);
    });

    test('handles a non-JSON 200 body without a LateInitializationError', () async {
      await expectLater(
        requestAiChatCompletion(
          request: (budget) async => _json('<html>bad gateway</html>', 200),
        ),
        throwsA(
          isA<AiResponseException>()
              .having((e) => e.message, 'message', contains('不是合法 JSON')),
        ),
      );
    });

    test('respects maxAttempts: 1 for connection tests', () async {
      var calls = 0;
      await expectLater(
        requestAiChatCompletion(
          maxAttempts: 1,
          initialBudget: kAiConnectionTestBudget,
          request: (budget) async {
            calls++;
            return _json(_okBody('', finishReason: 'length'), 200);
          },
        ),
        throwsA(isA<AiResponseException>()),
      );
      expect(calls, 1);
    });
  });
}
