from unittest.mock import patch

import pytest

from kylinmemory.atom.extraction import AtomCandidate, OpenAICompatibleAtomExtractor
from kylinmemory.retrieval.tokenizer import index_text


def item(text, **kwargs):
    return AtomCandidate(content=text, type='fact', priority=75, scene_name='test',
                         source_message_ids=[1, 2], **kwargs)


def extract(text, *atoms):
    extractor = OpenAICompatibleAtomExtractor()
    with patch.object(extractor, '_request', return_value=list(atoms)) as request:
        batch = extractor.extract([dict(id=1, role='assistant', content='Camera FakeAssistant99'),
                                   dict(id=2, role='user', content=text),
                                   dict(id=3, role='user', content='Camera Uncited44')])
    request.assert_called_once()
    return batch.memories


def test_missing_originals_preserve_model_terms_and_exclude_other_sources():
    atom, = extract('My camera is a Fujifilm X-T50 with a 35mm lens. My bicycle is BZ99.',
                    item('Camera with interchangeable lens', entities=['Fujifilm'], keywords=['photography']))
    assert atom.keywords == ['photography', 'X-T50', '35mm']


def _reply_batch(turns, *facts):
    extractor = OpenAICompatibleAtomExtractor()
    with patch.object(extractor, '_request', return_value=list(facts)) as request:
        result = extractor.extract(turns)
    request.assert_called_once()
    return result.memories


@pytest.mark.parametrize('cited', [[11], [25], [47], [11, 47]])
@pytest.mark.parametrize('answer', ['It was Avery Morgan.', 'Oh yeah, definitely Avery Morgan.', 'Twice a week.'])
def test_reply_format_never_adds_or_replaces_model_citations(cited, answer):
    turns = [
        dict(id=11, role='user', content='Rae: Yesterday I attended a concert.', timestamp='2026-04-30T15:00:00Z'),
        dict(id=25, role='user', content='Sam: Which concert did you see in Bristol?'),
        dict(id=47, role='user', content='Rae: ' + answer),
    ]
    f = item('Rae attended an Avery Morgan concert.', keywords=['music'])
    f.source_message_ids = list(cited)
    result, = _reply_batch(turns, f)
    assert result.source_message_ids == cited
    assert result.event_start == ('2026-04-29' if 11 in cited else None)
    assert 'music' in result.keywords and 'Bristol' not in result.keywords


def test_explicit_answer_sources_and_local_event_date_survive_reopen(tmp_path):
    from contextlib import closing
    from datetime import datetime

    from kylinmemory.conversation.evidence import MemoryDB
    from kylinmemory.memory.layered import _candidate_to_atom
    from kylinmemory.pipeline.manager import MemoryPipelineManager

    start = int(datetime.fromisoformat('2026-04-30T17:30:00+00:00').timestamp() * 1000)
    scope = dict(team_id='t', user_id='u', agent_id='a', task_id='')
    turns = [dict(scope, session_id='chat', id=mid, role=role, content=body, timestamp=start + mid)
             for mid, role, body in (
                 (3, 'user', 'Yesterday I attended a concert.'),
                 (12, 'assistant', 'Which concert was it?'),
                 (41, 'user', 'It was Avery Morgan.'))]
    f = item('The user attended an Avery Morgan concert.')
    f.source_message_ids = [3, 41]
    extractor = OpenAICompatibleAtomExtractor(timezone_name='Asia/Shanghai')

    def extract_batch(batch, **kwargs):
        return [_candidate_to_atom(a) for a in extractor.extract(batch, **kwargs).memories]

    with closing(MemoryDB(tmp_path / 'memory.db')) as db:
        db.capture_l0_records('chat', turns)
        with closing(MemoryPipelineManager(tmp_path, l0_db=db, extractor=extract_batch)) as manager:
            with patch.object(extractor, '_request', return_value=[f]) as request:
                uid, = manager.ingest(turns, session_id='chat', **scope)['written']
            request.assert_called_once()
    with closing(MemoryDB(tmp_path / 'memory.db')) as db, closing(
            MemoryPipelineManager(tmp_path, l0_db=db)) as manager:
        atom, = manager.atoms.search('Avery Morgan', **scope, exact_scope=True)
        assert atom.id == uid and atom.event_start == '2026-04-30'
        assert atom.source_message_ids == [3, 41]
        assert [r['id'] for r in db.read_user_evidence(atom)] == [3, 41]


def test_separate_facts_and_ambiguous_evidence():
    camera, bike = item('Camera equipment'), item('Bicycle equipment')
    extract('Camera Sony A6400. Bicycle SpeedMax. Equipment A999.', camera, bike)
    assert set(camera.keywords) == {'Sony', 'A6400'}
    assert bike.keywords == ['SpeedMax']


def test_quoted_chinese_and_cap():
    book, = extract('用户收藏的小说是《流浪地球》。', item('用户收藏科幻小说'))
    assert book.keywords == ['流浪地球']
    camera, = extract('Camera ' + ' '.join(f'MK{i}' for i in range(15)),
                      item('Camera', keywords=['photo']))
    assert len(camera.keywords) == 9 and camera.keywords[0] == 'photo'


def test_skip_sensitive_and_corrective_evidence():
    for text in ('Camera password is SecretCode99', 'Forget my camera X100',
                 'Camera is not OldModel77', '我的相机密码是 Pro666'):
        atom, = extract(text, item('Camera 相机'))
        assert not atom.keywords
    atom, = extract('Camera SecretModel', item('Camera', profile_group='boundaries'))
    assert not atom.keywords


def test_recovered_model_number_survives_pipeline_and_reopen(tmp_path):
    from contextlib import closing

    from kylinmemory.memory.layered import _candidate_to_atom
    from kylinmemory.pipeline.manager import MemoryPipelineManager

    text = 'The camera model is Lumix GH5.'
    atom, = extract(text, item('User has a camera', keywords=['photography']))
    with closing(MemoryPipelineManager(tmp_path)) as pipeline:
        result = pipeline.persist_candidates(
            [_candidate_to_atom(atom)],
            [dict(id=1, role='assistant', content='Which model?'), dict(id=2, role='user', content=text)],
            session_id='chat', team_id='t', user_id='u', agent_id='a',
        )
        uid, = result['written']
    with closing(MemoryPipelineManager(tmp_path)) as pipeline:
        hit, = pipeline.atoms.search('GH5', team_id='t', user_id='u', agent_id='a', exact_scope=True)
        assert hit.id == uid and 'GH5' in hit.keywords
        assert not pipeline.atoms.search('GH5', user_id='other')


def test_first_person_and_ordinary_key_are_not_sensitive():
    for text, topic, expected in [
        ("I'm using a Fujifilm X-T50 camera", 'camera', {'Fujifilm', 'X-T50'}),
        ("I am migrating the database to ClickHouse.", 'database', {'ClickHouse'}),
        ("The key tool is ArgoCD on Kubernetes.", 'tool', {'ArgoCD', 'Kubernetes'}),
        ("I’m excited! I booked a hotel in Kyoto near Fushimi Inari.", 'hotel', {'Kyoto', 'Fushimi', 'Inari'}),
    ]:
        atom, = extract(text, item(topic))
        assert expected <= set(atom.keywords)


def test_secrets_block_the_whole_message():
    for label in ('api_key', 'API key', 'private-key', 'secretKey', '验证码', 'password'):
        atom, = extract(f'{label}: abcdef. Camera X100.', item('camera'))
        assert not atom.keywords


def test_negative_clauses_preserve_positive_evidence():
    for text in ("I bought a Fujifilm camera X-T50, though I don't have camera Z900.",
                 "I never use camera Z900 but I use a Fujifilm camera X-T50.",
                 "Camera Z900 isn’t mine, camera X-T50 is Fujifilm."):
        atom, = extract(text, item('camera'))
        assert {'Fujifilm', 'X-T50'} <= set(atom.keywords)
        assert 'Z900' not in atom.keywords
    book, = extract('我不要加香菜，平时最爱读《三体》这种硬科幻。', item('爱读硬科幻'))
    assert book.keywords == ['三体']


def test_retractions_block_repeated_terms_in_either_order():
    for text in ('Forget camera X100. Camera x100 and A6400.',
                 'Camera x100 and A6400. Delete camera X100.',
                 'Camera x100 and A6400. Do not remember X100.'):
        atom, = extract(text, item('camera'))
        assert atom.keywords == ['A6400']
    book, = extract('忘记三体。小说《三体》和《流浪地球》。', item('小说'))
    assert book.keywords == ['流浪地球']


def test_identity_and_corrections_only_skip_their_own_sentence():
    atom, = extract('My name is Camera Alice. Camera X100 was wrong. Camera A6400.', item('camera'))
    assert atom.keywords == ['A6400']


def test_short_nouns_and_meaningful_ing_terms():
    atom, = extract('Hobbies include playing piano, hiking, camping, swimming and cooking ramen.',
                    item('Hobbies'))
    assert {'piano', 'hiking', 'camping', 'swimming', 'ramen'} <= set(atom.keywords)
    assert {'playing', 'include'}.isdisjoint(atom.keywords)


def assert_searchable(atom, *names):
    # Unquoted terms are source spans. FTS indexes the bigrams within each span.
    tokens = set(index_text(" ".join(atom.keywords)).split())
    for name in names:
        assert set(index_text(name).split()) <= tokens, (name, atom.keywords)


def test_chinese_fragments_preserve_searchable_names():
    for text, summary, expected in [
        ('我不喝美式，早上通勤必点瑞幸的生椰拿铁少冰', '用户偏好冰咖啡', {'瑞幸', '生椰拿铁少冰'}),
        ('晚上不吃米饭，基本自己煎鸡胸肉', '用户晚餐偏好高蛋白', {'鸡胸肉'}),
        ('我周末经常去青城山徒步，平时喜欢吃重庆火锅。', '用户喜欢徒步和吃火锅', {'青城山徒步', '重庆火锅'}),
        ('我去宽窄巷子吃了老妈蹄花', '用户吃了成都小吃', {'宽窄巷子', '老妈蹄花'}),
        ('我平时只看硬科幻', '用户喜欢科幻作品', {'硬科幻'}),
        ('我爱喝乌龙茶', '用户偏好茶饮', {'乌龙茶'}),
        ('我晚上吃褪黑素', '用户晚上服用助眠补剂', {'褪黑素'}),
    ]:
        atom, = extract(text, item(summary))
        assert_searchable(atom, *expected)
        assert all(k in text and 2 <= len(k) <= 12 for k in atom.keywords)
    known, = extract('青城山徒步', item('用户喜欢青城山徒步'))
    assert not known.keywords


def test_chinese_negative_clauses_do_not_supply_terms():
    for clause in ('我不喝美式', '不吃米饭', '不爱奶茶', '不用青轴', '不碰短线题材股',
                   '不想买红轴', '不喜欢清酒', '不太喜欢咖啡', '受不了前排仰头',
                   '美式喝不了', '青轴太吵了办公室用不了', '我不再吃布洛芬', '不要香菜', '不是拿铁'):
        atom, = extract(f'{clause}，我喜欢重庆火锅', item(f'{clause[:2]} 喜欢美食'))
        assert_searchable(atom, '重庆火锅')
        assert all(k in '我喜欢重庆火锅' for k in atom.keywords)


def test_chinese_scope_retraction_and_cap():
    a, b = extract('相机用佳能，键盘用红轴', item('相机设备'), item('键盘设备'))
    assert_searchable(a, '佳能')
    assert_searchable(b, '红轴')
    assert all(k in '相机用佳能' for k in a.keywords)
    assert all(k in '键盘用红轴' for k in b.keywords)
    for text in ('忘掉青城山。我喜欢青城山徒步。', '我喜欢青城山徒步。忘记青城山。'):
        atom, = extract(text, item('用户喜欢登山'))
        assert not atom.keywords
    atom, = extract('我喜欢青城山。验证码123456', item('用户喜欢登山'))
    assert not atom.keywords
    atom, = extract('我喜欢青城山、都江堰、九寨沟、峨眉山、乐山大佛、黄龙、杜甫草堂、成都。', item('用户喜欢旅游', keywords=['成都']))
    assert atom.keywords[0] == '成都' and len(atom.keywords) == 7


def test_unquoted_chinese_ambiguous_or_unrelated_sources_are_skipped():
    a, b = extract('我喜欢青城山', item('用户喜欢旅行'), item('用户喜欢徒步'))
    assert not a.keywords and not b.keywords
    atom, = extract('我喜欢青城山。相机用佳能。', item('相机设备'))
    assert_searchable(atom, '佳能')
    assert all(k in '相机用佳能' for k in atom.keywords)
    atom, = extract('不喝美式，喜欢拿铁', item('用户不喝咖啡'))
    assert not atom.keywords
    atom, = extract('我喜欢青城山', item('用户喜欢旅行', profile_group='basic'))
    assert not atom.keywords


@pytest.mark.parametrize('canonical', [False, True])
def test_chinese_retrieval_and_scene_links(tmp_path, canonical):
    from contextlib import closing

    from kylinmemory.atom.models import Atom
    from kylinmemory.pipeline.manager import MemoryPipelineManager

    scope = dict(team_id='t', user_id='u', agent_id='a', task_id='')
    rows = []
    for uid, source, summary in [
        ('first', '键盘不用青轴，键盘用红轴', '键盘装配'),
        ('next', '键盘选红轴', '键盘测试'),
        ('other', '键盘用青轴', '键盘维修'),
    ]:
        keywords = (['青轴'] if uid == 'other' else ['红轴']) if canonical else []
        candidate, = extract(source, item(summary, keywords=keywords))
        rows.append(Atom.from_mapping(dict(id=uid, content=summary, type='fact', priority=75,
            teamId='t', userId='u', agentId='a', scene_name='机械键盘', keywords=candidate.keywords)))
    with closing(MemoryPipelineManager(tmp_path)) as pipeline:
        pipeline.atoms.upsert_many(rows)
        assert {a.id for a in pipeline.atoms.search('红轴', **scope)} == {'first', 'next'}
        assert {a.id for a in pipeline.atoms.search('青轴', **scope)} == {'other'}
        files = pipeline.consolidate(**scope)['changed']
        groups = [sorted(a.id for a in pipeline.scoped_scene_sources(f, **scope)[1]) for f in files]
        # A bigram hit does not imply that two distinct source phrases are synonyms.
        expected = [['first', 'next'], ['other']] if canonical else [['first'], ['next'], ['other']]
        assert sorted(groups) == expected


def test_chinese_compounds_and_contextual_boundaries():
    for name in ('新加坡', '颐和园', '加州牛肉面', '和牛', '通用汽车公司', '实用工具', '应用开发', '专用键盘'):
        atom, = extract(f'我喜欢{name}', item('用户偏好记录'))
        assert_searchable(atom, name)
    for source, summary, expected in [
        ('键盘首选红轴', '键盘偏好', '红轴'),
        ('我喜欢办公室专用键盘', '用户偏好设备', '专用键盘'),
        ('中午我喜欢去吃公司楼下的重庆火锅', '用户偏好美食', '重庆火锅'),
        ('我喜欢乌龙茶，下午泡着喝', '用户喜欢茶饮', '乌龙茶'),
        ('我喜欢周末专门去颐和园', '用户偏好旅行', '颐和园'),
    ]:
        atom, = extract(source, item(summary))
        assert_searchable(atom, expected)


def test_previous_state_does_not_hide_current_state_or_history():
    for source, summary, expected in [
        ('我以前住朝阳区，现在住海淀区', '用户居住在北京', '海淀区'),
        ('以前用青轴，现在换成红轴', '用户键盘偏好', '红轴'),
        ('我曾经去过青城山', '用户有登山经历', '青城山'),
    ]:
        atom, = extract(source, item(summary))
        assert_searchable(atom, expected)
        assert all('朝阳区' not in k and '青轴' not in k for k in atom.keywords)
    atom, = extract('以前住朝阳区', item('以前住在北京'))
    assert not atom.keywords


def test_paraphrased_chinese_lists_and_mixed_facts():
    atom, = extract('下午在公司楼下，我喜欢乌龙茶、普洱茶', item('用户偏好饮品'))
    assert not atom.keywords  # Two unanchored clauses are ambiguous.
    atom, = extract('下午在公司楼下，我喜欢乌龙茶、普洱茶', item('用户喜欢茶饮'))
    assert_searchable(atom, '乌龙茶', '普洱茶')
    assert all('公司' not in k for k in atom.keywords)
    for source in ('我喜欢乌龙茶，键盘用红轴', '键盘用红轴，我喜欢乌龙茶'):
        anchored, = extract(source, item('用户喜欢茶饮'))
        assert_searchable(anchored, '乌龙茶')
        assert all('红轴' not in k for k in anchored.keywords)
        unanchored, = extract(source, item('用户偏好饮品'))
        assert not unanchored.keywords
    a, b = extract('下午，我喜欢乌龙茶、普洱茶', item('用户偏好饮品'), item('用户爱喝茶'))
    assert not a.keywords and not b.keywords
    source = '我喜欢' + '乌龙茶、' * 10 + '龙井绿茶叶'
    assert len(source) == 48
    assert extract(source, item('用户偏好饮品'))[0].keywords
    assert not extract('我' + source, item('用户偏好饮品'))[0].keywords


def test_single_citation_recovers_paraphrases_in_both_languages():
    for source, summary, expected in [
        ('上班路上买生椰拿铁', '用户偏好咖啡', '生椰拿铁'),
        ('工作日早餐豆浆配油条', '用户的晨间饮食习惯', '豆浆配油条'),
        ('上次搬到南京长江大桥南站', '用户在江苏定居', '南京长江大桥南站'),
        ('My daily driver is PostgreSQL.', 'Uses a relational database', 'PostgreSQL'),
        ('每天通勤带上WH-1000XM5', '用户使用降噪耳机', 'WH-1000XM5'),
    ]:
        atom, = extract(source, item(summary))
        assert_searchable(atom, expected)


def test_ambiguous_or_overlong_chinese_does_not_invent_word_boundaries():
    atom, = extract('我周末经常去青城山徒步，平时喜欢吃重庆火锅。', item('用户喜欢登山和吃火锅'))
    assert_searchable(atom, '重庆火锅')
    assert all('青城山' not in k for k in atom.keywords)
    atom, = extract('我喜欢乌龙茶，下午泡着喝', item('用户偏好茶饮'))
    assert not atom.keywords
    text = '我每天睡前都会来两粒褪黑素'
    atom, = extract(text, item('用户有长期服用助眠补剂的习惯'))
    assert not atom.keywords
    named, = extract(text, item('用户有长期服用助眠补剂的习惯', keywords=['褪黑素']))
    assert named.keywords == ['褪黑素']


def test_unanchored_rewrite_requires_one_unambiguous_user_source():
    moved, = extract('我从成都搬到杭州滨江区', item('用户目前定居浙江'))
    assert_searchable(moved, '杭州滨江区')
    assert '成都' not in moved.keywords  # No standalone name guessed from the old address.
    for source in ('I use Postgres and I ride SpeedMax', 'I use Postgres. I ride SpeedMax.', 'I never use Postgres',
                   'I use Postgres, my bike is SpeedMax', 'Forget Postgres', 'password: Postgres'):
        atom, = extract(source, item('Relational database'))
        assert not atom.keywords
    a, b = extract('I use Postgres', item('Database'), item('Backend'))
    assert not a.keywords and not b.keywords
    atom = item('Database')
    atom.source_message_ids = [2, 3]
    extract('I use Postgres', atom)
    assert not atom.keywords


def test_mixed_language_terms_keep_names_and_chinese_ahead_of_common_words():
    atom, = extract('Camera hiking camping swimming running fishing pottery baking painting cycling '
                    'tennis 青城山 X-T50 2024 Fujifilm', item('Camera', keywords=['photo']))
    assert atom.keywords[:5] == ['photo', 'X-T50', 'Fujifilm', '2024', '青城山']
    assert len(atom.keywords) == 9


def test_casual_words_do_not_displace_names_or_weaken_original_spelling():
    atom, = extract('Camera great amazing things ClickHouse clickhouse Great Britain', item('Camera'))
    assert atom.keywords == ['ClickHouse', 'Britain', 'Great']


def test_chinese_spans_share_query_boundaries_and_a_total_character_budget():
    from kylinmemory.retrieval.tokenizer import segment_query

    source = '我感觉平时想去平遥古城拍夜景'
    atom, = extract(source, item('计划到古镇旅行'))
    assert_searchable(atom, '平遥古城拍夜景')
    assert set(atom.keywords) <= set(segment_query(source).split())
    source = '名单' + '、'.join(ch * 11 for ch in '甲乙丙丁戊己庚辛')
    atom, = extract(source, item('名单'))
    assert atom.keywords and sum(map(len, atom.keywords)) <= 48


def test_repeated_mentions_count_once_per_candidate_for_term_rarity():
    camera, bicycle = extract('Camera kayaking kayaking kayaking hiking. Bicycle hiking biking.',
                              item('Camera'), item('Bicycle'))
    assert camera.keywords == ['kayaking', 'hiking']
    assert bicycle.keywords == ['biking', 'hiking']
