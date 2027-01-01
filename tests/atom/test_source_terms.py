from unittest.mock import patch

from kylinmemory.atom.extraction import AtomCandidate, OpenAICompatibleAtomExtractor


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
