from kylinmemory.user_profile.models import ProfileUpdate, UserProfile
from kylinmemory.user_profile.policy import apply_updates


def test_inference_cannot_overwrite_explicit_preference():
    profile = UserProfile(user_id='demo')
    path = 'basic.preferred_name'
    explicit = ProfileUpdate(path=path, value='小王', explicit=True, evidence_quote='请叫我小王')
    guess = ProfileUpdate(path=path, value='小李', confidence=0.99, evidence_quote='小李也参加了会议')
    assert apply_updates(profile, [explicit]).applied == [path]
    assert apply_updates(profile, [guess]).conflicts == [path]
    assert profile.entries[path].value == '小王'
