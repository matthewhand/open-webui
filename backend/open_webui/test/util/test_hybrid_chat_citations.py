from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, patch

from open_webui.retrieval import utils as retrieval
from open_webui.utils import middleware


class HybridQuestionTests(TestCase):
    def test_ignores_trailing_answer_instructions(self):
        self.assertEqual(
            retrieval.get_hybrid_search_question('What is the permit number? Answer briefly. Cite your source.'),
            'What is the permit number?',
        )

    def test_preserves_context_multiple_questions_and_search_commands(self):
        for prompt, expected in (
            (
                'For the northern depot, what is the code? What is the date? Reply in JSON.',
                'For the northern depot, what is the code? What is the date?',
            ),
            (
                'What does https://example.org/?q=report say? Answer in one sentence.',
                'What does https://example.org/?q=report say?',
            ),
            ('ما الرقم؟ أجب بإيجاز.', 'ما الرقم؟'),
            ('Summarize the permit instructions.', 'Summarize the permit instructions.'),
            ('', ''),
        ):
            with self.subTest(prompt=prompt):
                self.assertEqual(retrieval.get_hybrid_search_question(prompt), expected)

    def test_prioritizes_the_quoted_passage_without_dropping_other_excerpts(self):
        original = {'source': {'id': 'first'}, 'document': ['An unrelated result.'], 'metadata': [{}]}
        matching = {
            'source': {'id': 'second'},
            'document': ['Another result.', 'The NORTHERN depot permit\nnumber is 724.'],
            'metadata': [{'page': 0}, {'page': 1}],
            'distances': [0.4, 0.3],
        }
        query = 'What follows "The northern depot permit number is" in the report?'
        sources = retrieval.prioritize_quoted_question_text([original, matching], query)
        self.assertEqual(sources, [matching, original])
        self.assertEqual(sources[0]['metadata'], [{'page': 1}, {'page': 0}])
        self.assertEqual(sources[0]['distances'], [0.3, 0.4])
        self.assertEqual(sources[0]['document'][1], 'Another result.')


class ChatKnowledgeTests(IsolatedAsyncioTestCase):
    async def test_hybrid_uses_original_question_without_rewriting_it(self):
        body = {
            'messages': [{'role': 'user', 'content': 'What is the permit number? Include a citation. More context.'}],
            'metadata': {'files': [{'type': 'collection', 'id': 'fixture'}]},
        }
        question = 'What is the permit number? Include a citation.'
        emitter = AsyncMock()
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(RERANKING_FUNCTION=None)))
        with (
            patch.object(middleware.Config, 'get_many', AsyncMock(return_value={'rag.enable_hybrid_search': True})),
            patch.object(middleware, 'generate_queries', AsyncMock()) as rewrite,
            patch.object(middleware, 'get_sources_from_items', AsyncMock(return_value=[])) as retrieve,
        ):
            result, flags = await middleware.chat_completion_files_handler(
                request, body, {'__event_emitter__': emitter}, SimpleNamespace(), question=question
            )
        rewrite.assert_not_awaited()
        self.assertEqual(retrieve.await_args.kwargs['queries'], ['What is the permit number?'])
        self.assertEqual(result['messages'], body['messages'])
        self.assertEqual(flags, {'sources': [], 'empty_search': True})

    async def test_vector_only_search_retains_query_generation(self):
        body = {
            'model': 'fixture',
            'messages': [{'role': 'user', 'content': 'And the northern depot?'}],
            'metadata': {'files': [{'type': 'collection', 'id': 'fixture'}]},
        }
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(RERANKING_FUNCTION=None)))
        with (
            patch.object(middleware.Config, 'get_many', AsyncMock(return_value={'rag.enable_hybrid_search': False})),
            patch.object(
                middleware,
                'generate_queries',
                AsyncMock(
                    return_value={'choices': [{'message': {'content': '{"queries": ["northern depot permit"]}'}}]}
                ),
            ) as rewrite,
            patch.object(middleware, 'get_sources_from_items', AsyncMock(return_value=[])) as retrieve,
        ):
            await middleware.chat_completion_files_handler(
                request, body, {'__event_emitter__': AsyncMock()}, SimpleNamespace()
            )
        rewrite.assert_awaited_once()
        self.assertEqual(retrieve.await_args.kwargs['queries'], ['northern depot permit'])


class RetrievalSourcesTests(IsolatedAsyncioTestCase):
    async def sources(self, result):
        with (
            patch.object(retrieval.Config, 'get_many', AsyncMock(return_value={})),
            patch.object(retrieval, 'query_collection', AsyncMock(return_value=result)),
        ):
            return await retrieval.get_sources_from_items(
                request=None,
                items=[{'type': 'web_search', 'collection_name': 'web-search-fixture'}],
                queries=['What is the permit number?'],
                embedding_function=None,
                k=5,
                reranking_function=None,
                k_reranker=5,
                r=0,
                hybrid_bm25_weight=0.5,
                hybrid_search=True,
            )

    async def test_no_source_for_empty_or_blank_retrieval(self):
        for result in (
            {'documents': [], 'metadatas': []},
            {'documents': [[]], 'metadatas': [[]]},
            {'documents': [['   ']], 'metadatas': [[{}]]},
        ):
            with self.subTest(result=result):
                self.assertEqual(await self.sources(result), [])

    async def test_valid_excerpt_keeps_its_original_metadata_and_distance(self):
        result = {
            'documents': [['', 'The permit number is 724.']],
            'metadatas': [[{'name': 'blank'}, {'name': 'permit'}]],
            'distances': [[0.01, 0.6]],
        }
        (source,) = await self.sources(result)
        self.assertEqual(source['document'], ['The permit number is 724.'])
        self.assertEqual(source['metadata'], [{'name': 'permit'}])
        self.assertEqual(source['distances'], [0.6])
