from unittest import IsolatedAsyncioTestCase, TestCase

from open_webui.utils.json_codec import JSONCodec
from open_webui.utils.knowledge_citations import (
    EmptyKnowledgeCitationFilter,
    strip_empty_knowledge_citations,
    strip_empty_knowledge_response,
    strip_empty_knowledge_stream,
)


class EmptyKnowledgeCitationTests(TestCase):
    def test_removes_citations_without_changing_code_or_links(self):
        answer = 'Unknown [1][2, 3#page]. Code `v[1]`, links [1](https://example.org), and \\[2].'
        expected = 'Unknown . Code `v[1]`, links [1](https://example.org), and \\[2].'
        self.assertEqual(strip_empty_knowledge_citations(answer), expected)

    def test_fragmented_markers_fences_and_numeric_links(self):
        pieces = ['Unknown [', '1', '][', '2, 3#p', 'age]. ', '[1]', '(#chapter)\n`', '``python\na[1]\n``', '``']
        state = EmptyKnowledgeCitationFilter()
        actual = ''.join(state.feed(part) for part in pieces) + state.feed('', final=True)
        expected = 'Unknown . [1](#chapter)\n```python\na[1]\n````'
        self.assertEqual(actual, expected)

    def test_keeps_reasoning_and_only_filters_assistant_message_text(self):
        data = {
            'choices': [{'message': {'content': 'Unknown [1]', 'reasoning_content': 'Consider [2]'}}],
            'output': [
                {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'Unknown [3]'}]}
            ],
        }
        strip_empty_knowledge_response(data)
        self.assertEqual(data['choices'][0]['message'], {'content': 'Unknown ', 'reasoning_content': 'Consider [2]'})
        self.assertEqual(data['output'][0]['content'][0]['text'], 'Unknown ')


class EmptyKnowledgeStreamTests(IsolatedAsyncioTestCase):
    async def test_chat_completions_deltas_split_markers_and_keep_final_literal(self):
        async def provider():
            for part in ('Unknown [', '1', '] and a literal ['):
                yield f'data: {JSONCodec.dumps({"choices": [{"index": 0, "delta": {"content": part}}]})}\n\n'
            yield 'data: [DONE]\n\n'

        frames = []
        async for line in strip_empty_knowledge_stream(provider()):
            if line.startswith('data: {'):
                frames.append(JSONCodec.loads(line.removeprefix('data: ')))
        actual = ''.join(choice['delta'].get('content', '') for frame in frames for choice in frame.get('choices', []))
        self.assertEqual(actual, 'Unknown  and a literal [')

    async def test_responses_events_drop_markers_in_delta_and_final_text(self):
        async def provider():
            yield 'event: response.output_text.delta\n'
            for delta in ('No evidence [', '3]'):
                frame = {'type': 'response.output_text.delta', 'item_id': 'msg', 'content_index': 0, 'delta': delta}
                yield f'data: {JSONCodec.dumps(frame)}\n\n'
            done = {
                'type': 'response.output_text.done',
                'item_id': 'msg',
                'content_index': 0,
                'text': 'No evidence [3]',
            }
            yield f'data: {JSONCodec.dumps(done)}\n\n'

        lines = [line async for line in strip_empty_knowledge_stream(provider())]
        self.assertIn('event: response.output_text.delta\n', lines)
        frames = [JSONCodec.loads(line.removeprefix('data: ')) for line in lines if line.startswith('data: {')]
        self.assertEqual(''.join(frame.get('delta', '') for frame in frames), 'No evidence ')
        self.assertEqual(frames[-1]['text'], 'No evidence ')
