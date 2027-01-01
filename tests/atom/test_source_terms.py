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
