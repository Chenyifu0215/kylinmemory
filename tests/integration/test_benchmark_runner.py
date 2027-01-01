import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace


def test_dataset_replay_and_metrics(monkeypatch):
    path = Path(__file__).resolve().parents[1] / 'benchmarks/evaluate.py'
    spec = importlib.util.spec_from_file_location('memory_benchmark', path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    locomo = [{'conversation': {
        'session_1': [{'speaker': 'Lee', 'text': 'I bike.'}],
        'session_1_date_time': '1:56 pm on 8 May, 2023',
    }, 'qa': [{'question': 'What activity?', 'answer': 'biking', 'category': 1},
              {'question': 'What job?', 'category': 5}]}]
    dates = ['2023/05/20 (Sat) 02:21', '2023/06/01 (Thu) 02:21']
    sessions = [[{'role': 'user', 'content': item}] for item in ('I live in A', 'I moved to B')]
    longmem = [dict(question_id='q', question_type='knowledge-update', question='Where now?',
                    answer='B', haystack_dates=dates, haystack_sessions=sessions),
               dict(question_id='q2', question_type='multi-session', question='Where before?',
                    answer='A', haystack_dates=dates, haystack_sessions=sessions)]
    cases = [*module.load_cases(locomo, 'locomo'), *module.load_cases(longmem, 'longmemeval')]
    replayed = []

    class Memory:
        def __init__(self, home, session_id):
            self.session_id = session_id

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def ingest(self, messages, *, backfill):
            assert backfill is True
            replayed.append((self.session_id, messages[0]['content']))

        def switch_session(self, session_id):
            self.session_id = session_id

        def consolidate(self):
            return {'success': True}

        def commit(self):
            pass

        def context(self, _, *, multi_hop=False):
            return {'system': 'static context', 'request_context': 'query recall bridge' if multi_hop else 'query recall'}

    answers = {'What activity?': 'biking.', 'What job?': '', 'Where now?': 'B', 'Where before?': 'wrong'}
    backend = SimpleNamespace(make_memory=Memory, count_tokens=lambda text: len(text.split()),
                              answer=lambda question, _: answers[question])
    report = module.evaluate(cases, backend)
    assert report == {'single_hop': {'accuracy': 1, 'count': 1}, 'multi_hop': {'accuracy': 0, 'count': 1},
                      'knowledge_update': {'accuracy': 1, 'count': 1}, 'abstention': {'accuracy': 1, 'count': 1},
                      'mean_injected_tokens': 4, 'query_count': 4}
    assert replayed.count(('session-1', 'I moved to B')) == 2
    assert replayed[0] == ('session-0', 'Lee: I bike.')
    replayed.clear()
    comparison = module.evaluate(cases, backend, compare_multi_hop=True)
    assert comparison['multi_hop_off'] == report
    assert comparison['multi_hop_on'] == {**report, 'mean_injected_tokens': 5}
    assert replayed.count(('session-1', 'I moved to B')) == 2


def test_qa_reads_only_current_user_sources_in_scope():
    from contextlib import ExitStack
    from tests.benchmarks.retrieval_eval import TENANT, open_db, parse

    def fact(uid, content, ids):
        return parse(dict(id=uid, content=content, source_message_ids=ids,
                          teamId='t1', userId='u1', agentId='a1', type='fact',
                          priority=80, scene_name='project'))

    with ExitStack() as stack:
        store, recorder = open_db(stack)
        recorder.capture('s', [
            dict(id=i, role='assistant' if i == 2 else 'user', content=text, timestamp=1766000000+i)
            for i, text in enumerate(['Blue sky', 'Assistant only', 'Withdrawn detail', 'Blue sky',
                                      'Green field', 'Silver spoon', 'Yellow bird', 'Red sand', 'Overflow'], 1)
        ], session_id='s', **TENANT)
        recorder.capture('s2', [dict(id=10, role='user', content='Other user', timestamp=1766000020)],
                         session_id='s2', **dict(TENANT, user_id='u2'))
        store.upsert(fact('anchor', 'Project Mercury', list(range(1, 11))))
        store.upsert(fact('forgotten', 'Old location', [3]))
        store.expire('forgotten')
        hits, evidence = store.engine.qa_bundle('Mercury', **TENANT)
        assert hits[0][0].id == 'anchor'
        assert [row.message_id for row in evidence] == [1, 5, 6, 7, 8]
        assert not store.engine.qa_bundle('Mercury', **TENANT, backfill=False)[1]
        assert not store.engine.qa_bundle('Mercury', **dict(TENANT, user_id='u2'))[1]


def test_qa_uses_real_pipeline_and_respects_backend_budget():
    from tests.benchmarks.evaluate import Case, evaluate
    from tests.helpers import Model, config
    from kylinmemory import MemorySystem

    seen = []
    created = []

    def make_memory(home, session_id):
        created.append(home)
        cfg = config()
        cfg['user_profile']['enabled'] = False
        return MemorySystem(home, session_id=session_id, user_id='qa', config=cfg, client=Model())

    def answer(question, context):
        seen.append(context)
        return 'blue' if 'blue' in context else ''

    case = Case([[dict(role='user', content='请叫我小王，我的自行车是 blue。' + '很长的内容' * 240,
                       timestamp=1766000001)]], '小王', 'blue', 'locomo_c3')
    backend = SimpleNamespace(make_memory=make_memory, count_tokens=len, answer=answer)
    second = Case(case.sessions, '名字小王', 'blue', 'locomo_c4')
    report = evaluate([case, second], backend, qa=True, budget=900)
    assert len(created) == 1 and report['runs']['multi_hop_off']['query_count'] == 2
    assert report['runs']['multi_hop_off']['accuracy'] == 1
    assert len(seen[0]) <= 900 and '</memory-context>' in seen[0]


def test_live_assist_uses_model_path_and_never_fixture_rewrites(monkeypatch):
    from tests.benchmarks import live_assist
    from tests.benchmarks.retrieval_eval import quality

    def reply(**options):
        assert options['max_tokens'] == 64
        return dict(choices=[dict(message=dict(content='["artificialtoken"]'))],
                    model='test-model', usage=dict(total_tokens=7))

    monkeypatch.setattr(live_assist, 'call_llm', reply)
    result = quality(live=live_assist.LiveAssist(), top_k=10)
    stats = result['assist']
    assert stats['calls'] == stats['usable_rewrites'] > 0
    assert stats['tokens'] == stats['calls'] * 7
    assert result['recall5'] < 1 and result['recall10'] >= result['recall5']
    assert not stats['config']['learn_keywords'] and stats['config']['preference_fallback']


def test_qa_detailed_cases_keep_open_domain_temporal_and_preference():
    from tests.benchmarks.evaluate import load_cases

    questions = [dict(category=i, question='Q', answer='A') for i in range(1, 5)]
    cases = list(load_cases([dict(conversation={}, qa=questions)], 'locomo', detailed=True))
    assert [c.category for c in cases] == [f'locomo_c{i}' for i in range(1, 5)]
    assert cases[0].sessions is cases[-1].sessions
    categories = ['temporal-reasoning', 'single-session-preference']
    rows = [dict(haystack_dates=[], haystack_sessions=[], question_type=cat,
                 question_id='qa', question='Q', answer='A') for cat in categories]
    assert [c.category for c in load_cases(rows, 'longmemeval', detailed=True)] == categories
