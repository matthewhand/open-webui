"""Remove citation markers from a knowledge answer that has no evidence."""

import re

from open_webui.utils.json_codec import JSONCodec


_MARKER = re.compile(r'\\+|`+|~{3,}|\[')
_CITATION = re.compile(r'\d+(?:#[^,\]\s]+)?(?:,\s*\d+(?:#[^,\]\s]+)?)*', re.ASCII)


class EmptyKnowledgeCitationFilter:
    def __init__(self):
        self.pending = ''
        self.code_delimiter = ''

    def feed(self, chunk: str, *, final: bool = False) -> str:
        text = self.pending + chunk
        self.pending = ''
        result = []
        cursor = 0
        while match := _MARKER.search(text, cursor):
            start, end = match.span()
            marker = match[0]
            result.append(text[cursor:start])
            if end == len(text) and not final:
                self.pending = text[start:]
                return ''.join(result)

            if marker.startswith(('\u0060', '~')):
                # Do not interpret bracketed numbers inside inline code or fenced code.
                if not self.code_delimiter:
                    self.code_delimiter = marker
                elif marker == self.code_delimiter or (
                    len(self.code_delimiter) >= 3
                    and len(marker) >= len(self.code_delimiter)
                    and marker[0] == self.code_delimiter[0]
                ):
                    self.code_delimiter = ''
            elif marker.startswith('\\') and not self.code_delimiter:
                if len(marker) % 2 and end < len(text):
                    end += 1
            elif marker == '[' and not self.code_delimiter and end < len(text) and text[end] in '0123456789':
                closing = text.find(']', end, end + 160)
                if closing < 0 and not final and len(text) - start < 160:
                    self.pending = text[start:]
                    return ''.join(result)
                if closing >= 0 and _CITATION.fullmatch(text[end:closing]):
                    after = closing + 1
                    if not final and (after == len(text) or text[after:] == '['):
                        self.pending = text[start:]
                        return ''.join(result)
                    # Preserve numeric Markdown links and link reference definitions.
                    if not re.match(r'\(|:|\[(?![0-9])', text[after:]):
                        cursor = after
                        continue

            result.append(text[start:end])
            cursor = end
        result.append(text[cursor:])
        return ''.join(result)


def strip_empty_knowledge_citations(text: str) -> str:
    return EmptyKnowledgeCitationFilter().feed(text, final=True)


def strip_empty_knowledge_response(data: dict) -> None:
    for choice in data.get('choices') or []:
        message = choice.get('message') or {}
        if isinstance(content := message.get('content'), str):
            message['content'] = strip_empty_knowledge_citations(content)
    for item in data.get('output') or []:
        if item.get('type') == 'message' and item.get('role') == 'assistant':
            for part in item.get('content') or []:
                if part.get('type') == 'output_text' and isinstance(text := part.get('text'), str):
                    part['text'] = strip_empty_knowledge_citations(text)


async def strip_empty_knowledge_stream(body_iterator):
    """Filter assistant text in the provider's line-framed SSE or NDJSON."""
    chat_filters: dict[int, EmptyKnowledgeCitationFilter] = {}
    output_filters: dict[tuple, EmptyKnowledgeCitationFilter] = {}
    chat_headers = {}
    stream_prefix = 'data: '

    def finish_chat():
        for index, state in chat_filters.items():
            if remainder := state.feed('', final=True):
                frame = {
                    **chat_headers,
                    'choices': [{'index': index, 'delta': {'content': remainder}, 'finish_reason': None}],
                }
                ending = '\n\n' if stream_prefix else '\n'
                yield f'{stream_prefix}{JSONCodec.dumps(frame)}{ending}'
        chat_filters.clear()

    async for chunk in body_iterator:
        raw = chunk.decode('utf-8', 'replace') if isinstance(chunk, bytes) else chunk
        for line in re.findall(r'[^\n]*\n|[^\n]+$', raw):
            prefix = 'data: ' if line.startswith('data:') else ''
            payload = line.removeprefix('data:').strip() if prefix else line.strip()
            if payload == '[DONE]':
                for remainder in finish_chat():
                    yield remainder
            if not payload.startswith('{'):
                yield line
                continue
            try:
                data = JSONCodec.loads(payload)
            except JSONCodec.JSONDecodeError:
                yield line
                continue

            choices = data.get('choices') or []
            if choices:
                chat_headers = {key: data[key] for key in ('id', 'object', 'created', 'model') if key in data}
                stream_prefix = prefix
            for position, choice in enumerate(choices):
                delta = choice.get('delta')
                if not isinstance(delta, dict):
                    continue
                content = delta.get('content')
                if isinstance(content, str) or choice.get('finish_reason'):
                    index = choice.get('index', position)
                    state = chat_filters.setdefault(index, EmptyKnowledgeCitationFilter())
                    delta['content'] = state.feed(
                        content if isinstance(content, str) else '', final=bool(choice.get('finish_reason'))
                    )
                    if choice.get('finish_reason'):
                        chat_filters.pop(index)

            event = data.get('type')
            if event in ('response.output_text.delta', 'response.output_text.done'):
                key = (data.get('item_id'), data.get('content_index'))
                state = output_filters.setdefault(key, EmptyKnowledgeCitationFilter())
                if event == 'response.output_text.delta' and isinstance(data.get('delta'), str):
                    data['delta'] = state.feed(data['delta'])
                elif event == 'response.output_text.done' and isinstance(data.get('text'), str):
                    if remainder := state.feed('', final=True):
                        delta_event = {**data, 'type': 'response.output_text.delta', 'delta': remainder}
                        delta_event.pop('text', None)
                        yield f'data: {JSONCodec.dumps(delta_event)}\n\n'
                    data['text'] = strip_empty_knowledge_citations(data['text'])
            elif event in ('response.completed', 'response.incomplete', 'response.output_item.done'):
                response = data.get('response') or {'output': [data.get('item') or {}]}
                strip_empty_knowledge_response(response)

            line_end = line[len(line.rstrip('\r\n')) :]
            yield f'{prefix}{JSONCodec.dumps(data)}{line_end}'
    for remainder in finish_chat():
        yield remainder
