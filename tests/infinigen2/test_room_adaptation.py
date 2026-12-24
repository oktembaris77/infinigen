import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location('adapt_room', Path(__file__).resolve().parents[2]/'scripts/adapt_room.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_invalid_lock(tmp_path):
    source = tmp_path/'scene.blend'
    source.touch()
    (tmp_path/'metadata.json').write_text(json.dumps({'scene_objects': []}))
    result = mod.adapt(source, tmp_path/'out', 'l', ['unknown'])
    assert result['status'] == 'FAIL'
    assert not result['attempts']


def test_bounded_failure(tmp_path, monkeypatch):
    source = tmp_path/'scene.blend'
    source.touch()
    (tmp_path/'metadata.json').write_text(json.dumps({'scene_objects': [{'instance_id':'x','collider_only':False}], 'args':{'generators':['room_livingroom_rand']}, 'seed':'0x0'}))
    monkeypatch.setattr(mod, "plan_in_worker", lambda *a: tmp_path / "outline.json")
    calls = []
    def fail(cmd, **kwargs):
        calls.append(cmd)
        return type('Result', (), {'returncode':1})()
    monkeypatch.setattr(mod.subprocess, 'run', fail)
    result = mod.adapt(source, tmp_path/'out', 'l', ['x'], 2)
    assert result['status'] == 'FAIL' and len(calls) == 2
    assert 'not a proof' in result['reason']
