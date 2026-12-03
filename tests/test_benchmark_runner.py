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
