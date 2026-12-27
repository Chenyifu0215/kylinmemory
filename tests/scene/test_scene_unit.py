import json

from kylinmemory.scene.provenance import ProvenanceCache


def test_revision_index_tracks_replacement_and_removal(tmp_path):
    cache = ProvenanceCache(tmp_path)
    path = tmp_path / 'generation.json'
    for digest, source in [('a' * 64, 'first'), ('b' * 64, 'second')]:
        path.write_text(json.dumps(dict(scope='team', scene_digest=digest,
                                        input_refs=[source], output_refs=['project.md'])))
        assert cache.lookup('team') == {('project.md', digest): {source}}
        assert cache.lookup('other') == {}
    path.unlink()
    assert cache.lookup('team') == {}
