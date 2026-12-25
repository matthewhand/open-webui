import ast
import json
import logging
import sys
import types
from pathlib import Path
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

import aiohttp

REPO_BACKEND = Path(__file__).parents[2]
ROUTERS_IMAGES = REPO_BACKEND / 'routers' / 'images.py'
UTILS_CONNECTIONS = REPO_BACKEND / 'utils' / 'images' / 'connections.py'
TIMEOUT_SECONDS = 10


def _load_async_function(path: Path, name: str, namespace: dict):
    tree = ast.parse(path.read_text(), filename=str(path))
    node = next(
        item for item in tree.body if isinstance(item, ast.AsyncFunctionDef) and item.name == name
    )
    module = ast.Module(body=[node], type_ignores=[])
    exec(compile(module, str(path), 'exec'), namespace)
    return namespace[name]


class _FakeResponse:
    ok = True
    status = 200

    def __init__(self, payload):
        self._payload = payload

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def json(self, content_type=None):
        return self._payload


class _RecordingSession:
    def __init__(self, *, raise_timeout: bool = False):
        self.calls: list[tuple[str, object]] = []
        self.raise_timeout = raise_timeout

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs.get('timeout')))
        if self.raise_timeout:
            raise TimeoutError('simulated timeout')
        if url.endswith('/sdapi/v1/sd-models'):
            return _FakeResponse([{'title': 'mock.safetensors', 'model_name': 'mock'}])
        if url.endswith('/object_info'):
            return _FakeResponse(
                {'CheckpointLoaderSimple': {'input': {'required': {'ckpt_name': [['mock.safetensors']]}}}}
            )
        if url.endswith('/model/info'):
            return _FakeResponse({'data': []})
        return _FakeResponse(
            {
                'models': [
                    {
                        'name': 'models/imagen-mock',
                        'displayName': 'Mock Imagen',
                        'supportedGenerationMethods': ['predict'],
                    }
                ],
                'data': [{'id': 'gpt-image-mock'}],
            }
        )


def _base_namespace(session):
    async def get_session():
        return session

    stub_images = types.ModuleType('open_webui.routers.images')
    stub_images.raise_for_provider_status = AsyncMock()

    return {
        'aiohttp': aiohttp,
        'get_session': get_session,
        'raise_for_provider_status': stub_images.raise_for_provider_status,
        'get_headers_and_cookies': AsyncMock(return_value=({}, {})),
        'get_automatic1111_api_auth': lambda _key: '',
        'AIOHTTP_CLIENT_SESSION_SSL': True,
        'AIOHTTP_CLIENT_TIMEOUT_MODEL_LIST': TIMEOUT_SECONDS,
        'DEFAULT_GEMINI_IMAGE_MODEL': 'imagen-mock',
        'IMAGE_CAPABILITIES': ('image_generation', 'image_edit'),
        'JSONCodec': json,
        'logging': logging,
        'log': logging.getLogger('test.image_timeouts'),
        'Request': object,
        'UserModel': object,
        '_stub_images': stub_images,
    }


class ImageConnectionTimeoutTests(IsolatedAsyncioTestCase):
    def _with_stub_module(self, ns: dict):
        sys.modules.setdefault('open_webui', types.ModuleType('open_webui'))
        sys.modules.setdefault('open_webui.routers', types.ModuleType('open_webui.routers'))
        self._prev_images_mod = sys.modules.get('open_webui.routers.images')
        sys.modules['open_webui.routers.images'] = ns['_stub_images']

    def _restore_stub_module(self):
        if getattr(self, '_prev_images_mod', None) is None:
            sys.modules.pop('open_webui.routers.images', None)
        else:
            sys.modules['open_webui.routers.images'] = self._prev_images_mod

    async def test_all_four_connection_types_pass_finite_model_list_timeout(self):
        session = _RecordingSession()
        ns = _base_namespace(session)
        self._with_stub_module(ns)
        try:
            conn = {'id': 'mock', 'url': 'http://example.invalid', 'key': '', 'config': {}}

            gemini_fn = _load_async_function(ROUTERS_IMAGES, 'get_gemini_connection_models', dict(ns))
            comfy_fn = _load_async_function(ROUTERS_IMAGES, 'get_comfyui_connection_models', dict(ns))
            a1111_fn = _load_async_function(ROUTERS_IMAGES, 'get_automatic1111_connection_models', dict(ns))
            openai_fn = _load_async_function(UTILS_CONNECTIONS, 'get_openai_connection_models', dict(ns))

            await gemini_fn(conn)
            await comfy_fn(conn)
            await a1111_fn(conn)
            await openai_fn(None, conn, None)
        finally:
            self._restore_stub_module()

        expected_urls = [
            'http://example.invalid/models',
            'http://example.invalid/object_info',
            'http://example.invalid/sdapi/v1/sd-models',
            'http://example.invalid/models',
            'http://example.invalid/model/info',
        ]
        self.assertEqual([url for url, _ in session.calls], expected_urls)
        for url, timeout in session.calls:
            self.assertIsInstance(timeout, aiohttp.ClientTimeout, f'{url} missing ClientTimeout')
            self.assertEqual(timeout.total, TIMEOUT_SECONDS, f'{url} unexpected timeout.total')

    async def test_timeout_error_propagates_and_is_not_swallowed(self):
        session = _RecordingSession(raise_timeout=True)
        ns = _base_namespace(session)
        self._with_stub_module(ns)
        try:
            conn = {'id': 'mock', 'url': 'http://example.invalid', 'key': '', 'config': {}}

            for path, name, args in [
                (ROUTERS_IMAGES, 'get_gemini_connection_models', (conn,)),
                (ROUTERS_IMAGES, 'get_comfyui_connection_models', (conn,)),
                (ROUTERS_IMAGES, 'get_automatic1111_connection_models', (conn,)),
                (UTILS_CONNECTIONS, 'get_openai_connection_models', (None, conn, None)),
            ]:
                fn = _load_async_function(path, name, dict(ns))
                with self.assertRaises(TimeoutError, msg=f'{name} swallowed TimeoutError'):
                    await fn(*args)
        finally:
            self._restore_stub_module()

    def test_automatic1111_generation_checks_provider_status(self):
        lines = ROUTERS_IMAGES.read_text().splitlines()
        block = '\n'.join(lines[810:865])
        self.assertIn("connection['type'] == 'automatic1111'", block)
        self.assertIn('await raise_for_provider_status(r)', block)
